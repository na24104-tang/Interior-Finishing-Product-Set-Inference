"""Nested eight-project LOPO; reused source definitions live beside this file.

No old results or fitted caches are loaded. Run from any working directory.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from itertools import combinations, product
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter
import argparse, json, sys, platform
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from experiment_core import (TASKS,SEM,EARLY,UNKNOWN,Candidate,Preprocessor,
    SingleModel,ProductModel,feature_frames,raw_frame,read_data,
    product_metrics,semantic_metrics,semantic_candidates,decode,absent)

ROOT=Path(__file__).resolve().parents[1]
PROJECTS=tuple('ABCDEGHJ')
GROUPS=('G1','G1-SL-opt','G2','G4','Lookup')
THRESHOLDS=(.25,.35,.45,.50,.55,.65,.75)
# All four families compete inside the same nested project validation.
SEM_CONFIGS=semantic_candidates()
D,REFS,STATUS=read_data(ROOT/'inputs/sl-pr_4.0.csv')
FRAMES,EF=feature_frames(D)
assert set(D.Project)==set(PROJECTS)

def js(v): return json.dumps(v,ensure_ascii=False,default=str)
def key(scope): return ''.join(sorted(scope))
def ids(scope): return D.index[D.Project.isin(scope)].to_numpy()
def csv(rows,name): pd.DataFrame(rows).to_csv(ROOT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
def dump(v,p):
    temp=p.with_suffix('.tmp');joblib.dump(v,temp,compress=2);os.replace(temp,p)
def log(s):
    print(s,flush=True)
    with (ROOT/'logs/progress.log').open('a',encoding='utf-8') as f:
        f.write(pd.Timestamp.now(tz='Asia/Tokyo').isoformat()+' '+s+'\n')
def config(c):return dict(**asdict(c),candidate=c.id,parameters=js(c.params()))
def grid(task):
    # Keep the original six probes per family, then add matched weight and
    # transform probes plus the two additional geometry constructions.
    # This predeclared fractional grid is not a full Cartesian search.
    probes=[(v,ftr,'Log','SqrtBalanced' if v=='A' else 'None')
            for v,ftr in product(('A','B'),('All','noXYZ','Shape'))]
    probes += [('A','All','Log','None'),('A','All','Log','Balanced'),
               ('B','All','Raw','None'),('A','Shape','Raw','Balanced'),
               ('B','Relative','Raw','SqrtBalanced'),
               ('B','Shape+Storey','Log','Balanced')]
    return [Candidate(f,v,ftr,tr,w,'Single' if task=='SkirtingBoard' else 'BR')
            for f in ('RF','ExtraTrees','CatBoost','LightGBM')
            for v,ftr,tr,w in probes]
def matrix(fit,pred,c,early,trainsem=None,testsem=None):
    assert not set(fit)&set(pred)
    frame=raw_frame(FRAMES,c.feature)
    p=Preprocessor(c.feature,c.transform,early).fit(frame.loc[fit],EF.loc[fit],trainsem)
    x=p.transform(frame.loc[fit],EF.loc[fit],trainsem)
    z=p.transform(frame.loc[pred],EF.loc[pred],testsem)
    assert p.geo.n_fit_rows==len(fit)
    return p,x,z

def semantic_fit(scope,c):
    path=ROOT/'cache'/f'sem_{key(scope)}_{c.id}.joblib'
    if path.exists():return
    fit=ids(scope);pred=ids(set(PROJECTS)-set(scope))
    prep,x,z=matrix(fit,pred,c,True)
    predictions={}
    for t in SEM:
        y=D.loc[fit,t].to_numpy();ok=y!=UNKNOWN
        model=SingleModel().fit(x[ok],y[ok],c)
        predictions[t]=model.predict(z)
    dump(dict(fit_ids=fit,pred_ids=pred,prediction=predictions),path)

def precompute_semantics(workers):
    scopes=[s for n in (4,5,6,7) for s in combinations(PROJECTS,n)]
    jobs=[(s,c) for s in scopes for c in SEM_CONFIGS
          if not (ROOT/'cache'/f'sem_{key(s)}_{c.id}.joblib').exists()]
    log(f'Semantic precomputation: {len(jobs)} configurations, five targets each; {workers} workers')
    start=perf_counter()
    for n,_ in enumerate(Parallel(n_jobs=workers,return_as='generator_unordered',batch_size=1)(
            delayed(semantic_fit)(s,c) for s,c in jobs),1):
        if n%24==0 or n==len(jobs):log(f'Semantic configurations {n}/{len(jobs)}, {perf_counter()-start:.0f}s')

class Semantics:
    def __init__(self):self.cache={};self.choices={};self.scores=[];self.routes=[]
    def pack(self,scope,c):
        k=(key(scope),c.id)
        if k not in self.cache:self.cache[k]=joblib.load(ROOT/'cache'/f'sem_{k[0]}_{k[1]}.joblib')
        return self.cache[k]
    def choose(self,scope,t):
        scope=tuple(sorted(scope));k=(scope,t)
        if k not in self.choices:
            domain=sorted(set(D.loc[ids(scope),t])-{UNKNOWN});scores=[]
            for c in SEM_CONFIGS:
                mm=[]
                for p in scope:
                    pack=self.pack(set(scope)-{p},c);val=ids([p])
                    pos=pd.Index(pack['pred_ids']).get_indexer(val);assert (pos>=0).all()
                    y=D.loc[val,t].to_numpy();ok=y!=UNKNOWN
                    m,_=semantic_metrics(y[ok],pack['prediction'][t][pos][ok],domain);mm.append(m)
                scores.append(dict(scope=key(scope),task=t,**config(c),
                    accuracy=np.mean([m['accuracy'] for m in mm]),macro_f1=np.mean([m['macro_f1'] for m in mm])))
            best=min(scores,key=lambda r:(-r['accuracy'],-r['macro_f1'],r['candidate']))
            self.scores.extend(scores);self.choices[k]=next(c for c in SEM_CONFIGS if c.id==best['candidate'])
        return self.choices[k]
    def predict(self,scope,targets,context):
        assert not set(scope)&set(targets)
        val=ids(targets);result=pd.DataFrame(index=val,columns=SEM)
        for t in SEM:
            c=self.choose(scope,t);pack=self.pack(scope,c)
            pos=pd.Index(pack['pred_ids']).get_indexer(val)
            assert (pos>=0).all() and not set(pack['fit_ids'])&set(val)
            result[t]=pack['prediction'][t][pos]
            self.routes.append(dict(context=context,task=t,fit_projects=key(scope),selection_projects=key(scope),
                prediction_projects=key(targets),candidate=c.id,n_train=len(pack['fit_ids']),n_pred=len(val)))
        return result
    def oof(self,scope,context):
        return pd.concat([self.predict(set(scope)-{p},[p],context) for p in sorted(scope)]).sort_index()

def product_cache(scope,task,group,c,trainsem,testsem):
    path=ROOT/'cache'/f'product_{key(scope)}_{group}_{task}_{c.id}.joblib'
    if path.exists():return joblib.load(path)
    fit=ids(scope);pred=ids(set(PROJECTS)-set(scope))
    prep,x,z=matrix(fit,pred,c,group!='G1',trainsem,testsem)
    ok=STATUS[task].loc[fit].ne('unknown_missing').to_numpy()
    model=ProductModel().fit(x[ok],REFS[task].loc[fit[ok]],c)
    pack=dict(classes=model.classes,probabilities=model.proba(z),pred_ids=pred,fit_ids=fit)
    dump(pack,path);return pack

def tune(outer,scope,task,group,inner_sem,workers):
    path=ROOT/'cache'/f'choice_{outer}_{group}_{task}.joblib'
    if path.exists():return joblib.load(path)
    jobs=[]
    for val in sorted(scope):
        train=set(scope)-{val};a,b=inner_sem[key(train)] if group=='G2' else (None,None)
        for c in grid(task):jobs.append((train,c,a,b))
    packs=Parallel(n_jobs=workers,batch_size=1)(delayed(product_cache)(s,task,group,c,a,b) for s,c,a,b in jobs)
    by={(key(s),c.id):v for (s,c,_,_),v in zip(jobs,packs)}
    # Preserve source pooled OOF objective, now with seven whole-project folds.
    domain=sorted({v for i in ids(scope) for v in REFS[task][i]});scores=[]
    for c in grid(task):
        for h in ((None,) if task=='SkirtingBoard' else THRESHOLDS):
            truth=[];pred=[];fold_metrics=[]
            for val in sorted(scope):
                pack=by[key(set(scope)-{val}),c.id];vi=ids([val])
                pos=pd.Index(pack['pred_ids']).get_indexer(vi)
                pp=decode(pack['probabilities'][pos],pack['classes'],task,h)
                ok=STATUS[task].loc[vi].ne('unknown_missing').to_numpy()
                a=REFS[task].loc[vi[ok]].tolist();b=[tuple(sorted(x)) for x,k in zip(pp,ok) if k]
                truth.extend(a);pred.extend(b)
                m,_=product_metrics(a,b,domain);fold_metrics.append(dict(inner_validation=val,**m))
            m,_=product_metrics(truth,pred,domain)
            scores.append(dict(outer_project=outer,group=group,task=task,threshold=h,**config(c),**m,
                               project_equal_exact=np.mean([x['exact_match'] for x in fold_metrics]),
                               fold_metrics=js(fold_metrics)))
    best=min(scores,key=lambda r:(-r['exact_match'],-r['macro_f1'],-r['jaccard'],r['candidate'],r['threshold'] or 0))
    c=next(c for c in grid(task) if c.id==best['candidate'])
    result=(c,best['threshold'],scores);dump(result,path);return result

def record_predictions(pred,outer,group,task,seen):
    rows=[]
    for i,p in pred.items():
        y=REFS[task][i];p=tuple(sorted(p));actual=lambda x:{v for v in x if v.startswith('Pr_')}
        rows.append(dict(outer_project=outer,project=D.at[i,'Project'],sample_id=int(i),Guid=D.at[i,'Guid'],
            LongName=D.at[i,'LongName'],Storey=D.at[i,'Storey'],group=group,task=task,
            truth=js(y),prediction=js(p),reference_status=STATUS[task][i],
            exact_correct=y==p,seen_label_subset=set(y)<=seen,unseen_labels=js(sorted(set(y)-seen)),
            insert_products=js(sorted(actual(y)-actual(p))),delete_products=js(sorted(actual(p)-actual(y))),
            reference_no_pr=absent(task) in y,prediction_no_pr=absent(task) in p))
    return rows

def lookup(fit,test,task,trainsem,testsem,outer):
    levels=[('condition',[*EARLY,'SL',f'Ss_{task}']),('Ss',[f'Ss_{task}']),('SL',['SL']),
            ('SL_L2',['SL_L2']),('SL_L1',['SL_L1']),('global',[])]
    a=EF.loc[fit,EARLY].join(trainsem);b=EF.loc[test,EARLY].join(testsem)
    maps=[];records=[];routes=[]
    for level,cols in levels:
        cc={}
        for i in fit:
            if STATUS[task][i]=='unknown_missing':continue
            k=tuple(a.loc[i,cols]) if cols else ()
            cc.setdefault(k,Counter()).update([REFS[task][i]])
        mm={k:min(c,key=lambda x:(-c[x],x)) for k,c in cc.items()};maps.append(mm)
        records.extend(dict(outer_project=outer,task=task,level=level,key=js(k),prediction=js(v),
            frequency=cc[k][v],support=sum(cc[k].values())) for k,v in mm.items())
    pp={}
    for i in test:
        for depth,((level,cols),mm) in enumerate(zip(levels,maps)):
            k=tuple(b.loc[i,cols]) if cols else ()
            if k in mm:
                pp[i]=mm[k];routes.append(dict(outer_project=outer,project=outer,sample_id=int(i),task=task,
                    level=level,fallback_depth=depth));break
    return pd.Series(pp),records,routes

def final_fit(outer,scope,task,group,c,h,trainsem,testsem):
    fit,test=ids(scope),ids([outer]);prep,x,z=matrix(fit,test,c,group!='G1',trainsem,testsem)
    ok=STATUS[task].loc[fit].ne('unknown_missing').to_numpy()
    model=ProductModel().fit(x[ok],REFS[task].loc[fit[ok]],c)
    bundle=dict(preprocessor=prep,model=model,config=c,threshold=h,fit_ids=fit,
                training_semantics=trainsem,seed=42,outer_project=outer)
    dump(bundle,ROOT/'models'/f'{outer}_{group}_{task}.joblib')
    pp=pd.Series([tuple(sorted(v)) for v in decode(model.proba(z),model.classes,task,h)],index=test)
    extra=[];importance=[]
    if group=='G2':
        frame=raw_frame(FRAMES,c.feature)
        oracle=prep.transform(frame.loc[test],EF.loc[test],D.loc[test,list(SEM)])
        extra=pd.Series([tuple(sorted(v)) for v in decode(model.proba(oracle),model.classes,task,h)],index=test)
        # Post-fit heldout interpretation, never read by any selection function.
        valid=STATUS[task].loc[test].ne('unknown_missing').to_numpy()
        base=np.mean([a==b for a,b in zip(REFS[task].loc[test[valid]],pp.loc[test[valid]])])
        for label in ('Spatial fields','Known prefixes','Predicted semantics'):
            for repeat in range(5):
                rng=np.random.default_rng(42000+PROJECTS.index(outer)*100+repeat)
                order=rng.permutation(len(test));f=frame.loc[test].copy();ef=EF.loc[test].copy();se=testsem.loc[test].copy()
                if label=='Spatial fields':
                    f.iloc[:,:]=f.iloc[order].to_numpy();ef['StoreyType']=ef['StoreyType'].iloc[order].to_numpy()
                elif label=='Known prefixes':ef.loc[:,EARLY]=ef[EARLY].iloc[order].to_numpy()
                else:se.iloc[:,:]=se.iloc[order].to_numpy()
                zz=prep.transform(f,ef,se)
                perm=decode(model.proba(zz),model.classes,task,h)
                score=np.mean([a==tuple(sorted(b)) for a,b,k in zip(REFS[task].loc[test],perm,valid) if k])
                importance.append(dict(outer_project=outer,task=task,feature_group=label,repeat=repeat,
                    baseline_exact=base,permuted_exact=score,importance=base-score,seed=42000+PROJECTS.index(outer)*100+repeat))
    return pp,extra,importance,prep

def run(workers):
    sem=Semantics();allpred=[];configs=[];cv=[];sem_predictions=[];mappings=[];routes=[];importance=[];splits=[];cleaning=[]
    for outer in PROJECTS:
        scope=set(PROJECTS)-{outer};fit,test=ids(scope),ids([outer]);start=perf_counter()
        log(f'Outer {outer}: {len(fit)} development, {len(test)} test spaces')
        inner_sem={}
        for val in sorted(scope):
            train=scope-{val};ctx=f'outer={outer}/inner={val}'
            a=sem.oof(train,ctx+'/train_oof');b=sem.predict(train,set(PROJECTS)-train,ctx+'/heldout')
            inner_sem[key(train)]=(a,b)
            for i in D.index:splits.append(dict(outer_project=outer,inner_validation=val,sample_id=int(i),
                project=D.at[i,'Project'],role='outer_test' if i in set(test) else 'inner_validation' if D.at[i,'Project']==val else 'inner_train'))
        trainsem=sem.oof(scope,f'outer={outer}/final_train_oof')
        testsem=sem.predict(scope,[outer],f'outer={outer}/test')
        joined=pd.concat([trainsem.assign(role='train_oof'),testsem.assign(role='test')])
        joined.rename_axis('sample_id').to_csv(ROOT/'tables'/f'semantics_{outer}.csv',encoding='utf-8-sig')
        for i in test:
            for t in SEM:sem_predictions.append(dict(outer_project=outer,project=outer,sample_id=int(i),task=t,truth=D.at[i,t],prediction=testsem.at[i,t]))
        # Save the exact selected stage-one models for outer-test replay.
        for t in SEM:
            c=sem.choose(scope,t);prep,x,z=matrix(fit,test,c,True)
            y=D.loc[fit,t].to_numpy();ok=y!=UNKNOWN;model=SingleModel().fit(x[ok],y[ok],c)
            assert np.array_equal(model.predict(z),testsem[t].to_numpy())
            dump(dict(preprocessor=prep,model=model,config=c,fit_ids=fit,seed=42),ROOT/'models'/f'{outer}_stage1_{t}.joblib')
            configs.append(dict(outer_project=outer,group='Stage1',task=t,threshold=None,**config(c)))
        for task in TASKS:
            seen={v for i in fit for v in REFS[task][i]}
            for group in ('G1','G1-SL-opt','G2'):
                c,h,scores=tune(outer,scope,task,group,inner_sem,workers);cv.extend(scores)
                a,b=(trainsem,testsem) if group=='G2' else (None,None)
                pp,oracle,imp,prep=final_fit(outer,scope,task,group,c,h,a,b)
                allpred.extend(record_predictions(pp,outer,group,task,seen));importance.extend(imp)
                configs.append(dict(outer_project=outer,group=group,task=task,threshold=h,**config(c)))
                cleaning.extend(dict(outer_project=outer,group=group,task=task,**r) for r in prep.geo.rules)
                if group=='G2':
                    allpred.extend(record_predictions(oracle,outer,'G4',task,seen))
                    configs.append(dict(outer_project=outer,group='G4',task=task,threshold=h,**config(c)))
            pp,mm,rr=lookup(fit,test,task,trainsem,testsem,outer)
            allpred.extend(record_predictions(pp,outer,'Lookup',task,seen));mappings.extend(mm);routes.extend(rr)
            log(f'Outer {outer} {task}: three independent selections complete')
        for rows,name in [(allpred,'product_predictions'),(configs,'selected_models'),(cv,'product_cv'),
            (sem_predictions,'stage1_predictions'),(sem.scores,'semantic_cv'),(sem.routes,'semantic_lineage'),
            (mappings,'lookup_mapping'),(routes,'lookup_routes'),(importance,'permutation_importance'),
            (splits,'inner_assignments'),(cleaning,'fitted_cleaning')]:csv(rows,name)
        log(f'Outer {outer} complete in {perf_counter()-start:.0f}s')

def protocol():
    for folder in ('tables','models','cache','figures','logs'):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    import sklearn,scipy,catboost,lightgbm
    files=list((ROOT/'scripts').glob('*.py'))+list((ROOT/'scripts/src').glob('*.py'))+list((ROOT/'inputs').iterdir())
    hashes={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}
    path=ROOT/'protocol.json'
    cfg=dict(seed=42,bootstrap_seed=42,bootstrap_repetitions=10000,projects=PROJECTS,groups=GROUPS,
        product_candidates_per_task_group=len(grid(TASKS[0])),product_grid={t:[config(c) for c in grid(t)] for t in TASKS},
        search_design='predeclared fractional grid; 12 product candidates per family; all original RF/ExtraTrees candidates retained; identical grid in G1/G1-SL-opt/G2',
        weights='training-only sample weights: None=1; SqrtBalanced=sqrt(n/(K*n_class)); Balanced=n/(K*n_class); normalized to mean 1; BR weights computed separately per binary label',
        semantic_grid=[config(c) for c in SEM_CONFIGS],thresholds=THRESHOLDS,
        product_selection='pooled project-OOF exact_match > macro_f1 > jaccard; candidate ID, threshold ascending',
        semantic_selection='equal-project mean accuracy > macro_f1; candidate ID ascending',
        semantics='nested project OOF for product training and Lookup; all selections exclude predicted projects',
        G4='same fitted G2 product object, preprocessing and threshold; reference semantics only at outer test',
        inference='paired project bootstrap percentile interval; exact two-sided sign-flip test; Holm across four tasks per metric',
        package_instructions='documents are provenance only; current user request controls experiment',
        versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__,lightgbm=lightgbm.__version__),
        hashes=hashes)
    # Cache guard covers only fitting sources; report/plot edits do not invalidate fits.
    signature=sha256(js({k:v for k,v in hashes.items() if k.startswith('inputs/') or k.endswith(('run_lopo.py','experiment_core.py','feature_pipeline.py','preprocessing.py'))}).encode()).hexdigest()
    guard=ROOT/'cache/protocol_signature.json'
    if guard.exists():assert json.loads(guard.read_text())['signature']==signature,'Model/data changed: use a fresh output directory'
    else:guard.write_text(js(dict(signature=signature)),encoding='utf-8')
    path.write_text(js(cfg),encoding='utf-8')
    csv([dict(outer_project=o,project=p,role='test' if p==o else 'development',seed=42,n=len(ids([p]))) for o,p in product(PROJECTS,repeat=2)],'outer_assignments')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['semantic','lopo','all'],default='all');ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args();protocol()
    with threadpool_limits(1):
        if args.phase in ('semantic','all'):precompute_semantics(args.workers)
        if args.phase in ('lopo','all'):run(args.workers)
