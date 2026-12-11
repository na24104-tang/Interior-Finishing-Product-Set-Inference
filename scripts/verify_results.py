"""Independent reconciliation of saved predictions, tables, fitted models and figures."""
from pathlib import Path
from collections import Counter
from itertools import product
from hashlib import sha256
import json,zipfile,sys
import numpy as np
import pandas as pd
import joblib
import xml.etree.ElementTree as ET
from run_lopo import ROOT,D,REFS,STATUS,FRAMES,EF,PROJECTS,GROUPS,TASKS,SEM,ids,grid,SEM_CONFIGS,THRESHOLDS
from experiment_core import raw_frame,decode

T=ROOT/'tables';checks=[]
def read(n):return pd.read_csv(T/f'{n}.csv',encoding='utf-8-sig',float_precision='round_trip')
def check(name,condition,detail=''):
    condition=bool(condition);checks.append(dict(check=name,passed=condition,detail=detail))
    if not condition:raise AssertionError(name+': '+str(detail))
def close(a,b):return bool(np.allclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True))
def main():
    pred=read('product_predictions');pred['y']=pred.truth.map(lambda s:set(json.loads(s)));pred['p']=pred.prediction.map(lambda s:set(json.loads(s)))
    outer=read('outer_assignments');tests=outer.loc[outer.role.eq('test')]
    check('Exactly eight distinct outer tests',len(tests)==8 and tests.project.nunique()==8 and (tests.outer_project==tests.project).all())
    check('Seven development projects each outer',outer.loc[outer.role.eq('development')].groupby('outer_project').size().eq(7).all())
    check('Every space has five groups times four categories',len(pred)==len(D)*20 and not pred.duplicated(['sample_id','group','task']).any()
        and pred.groupby('sample_id').size().eq(20).all(),f'{len(pred)} predictions; {len(D)} spaces')
    check('Prediction project matches unique source space',all(D.at[r.sample_id,'Project']==r.project==r.outer_project for r in pred.itertuples()))
    check('No G3 in new experiments','G3' not in set(pred.group))
    lineage=read('semantic_lineage');bad=[]
    for r in lineage.itertuples():
        fit=set(r.fit_projects);selection=set(r.selection_projects);targets=set(r.prediction_projects)
        outer_project=r.context.split('outer=')[1][0]
        if fit&targets or selection&targets or outer_project in fit|selection:bad.append(r.context)
    check('All recorded semantic routes exclude targets and outer test from fitting and selection',not bad,f'{len(lineage)} task routes audited')
    inner=read('inner_assignments');valid=inner.loc[inner.role.eq('inner_validation')]
    check('Seven project inner folds in each outer',valid.groupby('outer_project').inner_validation.nunique().eq(7).all())
    check('Inner validation contains only designated project',(valid.project==valid.inner_validation).all())
    train=inner.loc[inner.role.eq('inner_train')]
    check('Inner training excludes both heldout projects',((train.project!=train.inner_validation)&(train.project!=train.outer_project)).all())
    configs=read('selected_models');cv=read('product_cv')
    families={'RF','ExtraTrees','CatBoost','LightGBM'}
    check('All four families in stage-one search', {c.family for c in SEM_CONFIGS}==families)
    semantic_cv=read('semantic_cv')
    expected_sem={c.id for c in SEM_CONFIGS}
    check('Every semantic selection evaluated the complete declared grid',
          all(set(z.candidate)==expected_sem for _,z in semantic_cv.groupby(['scope','task'])))
    for r in configs.loc[configs.group.eq('Stage1')].itertuples():
        scope=''.join(p for p in PROJECTS if p!=r.outer_project)
        scores=semantic_cv.loc[semantic_cv.scope.eq(scope)&semantic_cv.task.eq(r.task)]
        winner=scores.sort_values(['accuracy','macro_f1','candidate'],ascending=[False,False,True]).iloc[0]
        check(f'Stage-one selection replay {r.outer_project}/{r.task}',winner.candidate==r.candidate)
    for task in TASKS:
        candidates=grid(task)
        check('Product grid has four equal family budgets '+task,
              Counter(c.family for c in candidates)==dict.fromkeys(families,12))
        check('Unique candidate IDs '+task,len({c.id for c in candidates})==len(candidates))
        check('Five feature sets, two transforms and three weights '+task,
              {c.feature for c in candidates}=={'All','noXYZ','Shape','Relative','Shape+Storey'}
              and {c.transform for c in candidates}=={'Raw','Log'}
              and {c.weight for c in candidates}=={'None','SqrtBalanced','Balanced'})
        check('Weights supported for every product candidate '+task,
              all(c.method==('Single' if task=='SkirtingBoard' else 'BR') for c in candidates))
    for o,t,g in product(PROJECTS,TASKS,('G1','G1-SL-opt','G2')):
        z=cv.loc[cv.outer_project.eq(o)&cv.task.eq(t)&cv.group.eq(g)]
        expected={c.id for c in grid(t)}
        check(f'Equal search budget {o}/{g}/{t}',len(z)==len(expected)*(1 if t=='SkirtingBoard' else len(THRESHOLDS)) and set(z.candidate)==expected)
        ranked=z.assign(h=z.threshold.fillna(0)).sort_values(['exact_match','macro_f1','jaccard','candidate','h'],ascending=[False,False,False,True,True]).iloc[0]
        chosen=configs.loc[configs.outer_project.eq(o)&configs.task.eq(t)&configs.group.eq(g)].iloc[0]
        check(f'Selection replay {o}/{g}/{t}',ranked.candidate==chosen.candidate and (t=='SkirtingBoard' or close(ranked.threshold,chosen.threshold)))
    primary=read('rq1_by_project');metric_checks=0
    for r in primary.itertuples():
        z=pred.loc[pred.project.eq(r.project)&pred.group.eq(r.group)&pred.task.eq(r.task)&pred.reference_status.ne('unknown_missing')]
        if r.scope=='seen_subset':z=z.loc[z.seen_label_subset]
        if not len(z):continue
        domain=json.loads(r.macro_domain);a=z.y.tolist();b=z.p.tolist()
        exact=np.mean([x==y for x,y in zip(a,b)]);jac=np.mean([len(x&y)/len(x|y) if x|y else 1 for x,y in zip(a,b)])
        f1=[]
        for label in domain:
            tp=sum(label in x and label in y for x,y in zip(a,b));fp=sum(label not in x and label in y for x,y in zip(a,b));fn=sum(label in x and label not in y for x,y in zip(a,b))
            f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        check(f'RQ1 independent set/count recomputation {r.project}/{r.group}/{r.task}/{r.scope}',close([exact,np.mean(f1),jac],[r.exact_match,r.macro_f1,r.jaccard]));metric_checks+=1
    means=read('rq1_equal_project_mean')
    for r in means.itertuples():
        z=primary.loc[primary.group.eq(r.group)&primary.task.eq(r.task)&primary.scope.eq(r.scope)]
        check(f'RQ1 equal mean {r.group}/{r.task}/{r.scope}',close(z[['exact_match','macro_f1','jaccard']].mean(),[r.exact_match,r.macro_f1,r.jaccard]))
    four=read('all_four_by_project')
    for r in four.itertuples():
        z=pred.loc[pred.project.eq(r.project)&pred.group.eq(r.group)]
        flags=z.assign(correct=[a==b for a,b in zip(z.y,z.p)]).groupby('sample_id').correct.all()
        check(f'Four-task simultaneous accuracy {r.project}/{r.group}',len(flags)==r.n and close(flags.mean(),r.all_four_accuracy))
    from sklearn.metrics import accuracy_score,f1_score
    stage=read('stage1_predictions');stage_scores=read('stage1_by_project')
    for r in stage_scores.itertuples():
        z=stage.loc[stage.project.eq(r.project)&stage.task.eq(r.task)&stage.truth.ne('<UNKNOWN>')]
        domain=sorted(set(D[r.task])-{'<UNKNOWN>'})
        check(f'Stage-one independent metrics {r.project}/{r.task}',close([accuracy_score(z.truth,z.prediction),
            f1_score(z.truth,z.prediction,labels=domain,average='macro',zero_division=0)],[r.accuracy,r.macro_f1]))
    paired=read('rq1_paired_differences');stats=read('rq1_paired_inference')
    for r in stats.itertuples():
        delta=paired.loc[paired.task.eq(r.task)&paired.scope.eq(r.scope)&paired.metric.eq(r.metric)].sort_values('project').difference.to_numpy()
        rng=np.random.default_rng(42);boot=np.mean(delta[rng.integers(0,len(delta),(10000,len(delta)))],axis=1)
        signs=np.array(list(product((-1,1),repeat=len(delta))));pvalue=np.mean(np.abs(np.mean(signs*delta,axis=1))>=abs(delta.mean())-1e-15)
        check(f'Project bootstrap and exact paired test {r.task}/{r.scope}/{r.metric}',close([delta.mean(),*np.quantile(boot,[.025,.975]),pvalue],[r.mean_difference,r.ci_low,r.ci_high,r.p_raw]))
    for (scope,metric),z in stats.groupby(['scope','metric']):
        order=z.p_raw.sort_values();adjusted=np.minimum(1,np.maximum.accumulate(order.to_numpy()*np.arange(4,0,-1)))
        check(f'Holm four-category adjustment {scope}/{metric}',close(z.loc[order.index,'p_holm'],adjusted))
    # Full model replay, including the frozen-model G4 substitution.
    for o in PROJECTS:
        test=ids([o]);fit=ids(set(PROJECTS)-{o});sem=read('semantics_'+o).set_index('sample_id')
        testsem=sem.loc[test,list(SEM)]
        check(f'Outer train OOF semantics coverage {o}',set(sem.index)==set(D.index) and sem.loc[fit,'role'].eq('train_oof').all())
        for g,t in product(('G1','G1-SL-opt','G2'),TASKS):
            b=joblib.load(ROOT/'models'/f'{o}_{g}_{t}.joblib');c=b['config'];frame=raw_frame(FRAMES,c.feature)
            check(f'Outer fitted IDs {o}/{g}/{t}',set(b['fit_ids'])==set(fit) and not set(b['fit_ids'])&set(test))
            check(f'Preprocessor training scope {o}/{g}/{t}',b['preprocessor'].geo.n_fit_rows==len(fit) and b['preprocessor'].early==(g!='G1'))
            if g=='G2':
                check(f'G2 fitted on saved training OOF semantics {o}/{t}',np.array_equal(b['training_semantics'].loc[fit,list(SEM)].to_numpy(),sem.loc[fit,list(SEM)].to_numpy()))
            else:check(f'Direct models exclude predicted semantics {o}/{g}/{t}',b['training_semantics'] is None)
            for branch,ss in [(g,testsem if g=='G2' else None)]+([('G4',D.loc[test,list(SEM)])] if g=='G2' else []):
                x=b['preprocessor'].transform(frame.loc[test],EF.loc[test],ss)
                pp=decode(b['model'].proba(x),b['model'].classes,t,b['threshold'])
                saved=pred.loc[pred.project.eq(o)&pred.group.eq(branch)&pred.task.eq(t)].set_index('sample_id').loc[test,'p']
                check(f'Fitted prediction replay {o}/{branch}/{t}',all(set(a)==bb for a,bb in zip(pp,saved)))
            check(f'Product vocabulary training-only {o}/{g}/{t}',set(b['model'].classes)<={v for i in fit for v in REFS[t][i]})
        for t in SEM:
            b=joblib.load(ROOT/'models'/f'{o}_stage1_{t}.joblib');c=b['config'];frame=raw_frame(FRAMES,c.feature)
            pp=b['model'].predict(b['preprocessor'].transform(frame.loc[test],EF.loc[test]))
            check(f'Stage-one prediction replay {o}/{t}',np.array_equal(pp,testsem[t].to_numpy()))
    # Lookup replay from saved OOF semantics and training labels, without using old results.
    levels=[('condition',['SL_L1','SL_L2','SL',None]),('Ss',[None]),('SL',['SL']),('SL_L2',['SL_L2']),('SL_L1',['SL_L1']),('global',[])]
    for o,t in product(PROJECTS,TASKS):
        sem=read('semantics_'+o).set_index('sample_id');features=EF[['SL_L1','SL_L2']].join(sem[list(SEM)])
        maps=[]
        for level,cols in levels:
            cols=[f'Ss_{t}' if c is None else c for c in cols];cc={}
            for i in ids(set(PROJECTS)-{o}):
                if STATUS[t][i]=='unknown_missing':continue
                k=tuple(features.loc[i,cols]) if cols else ();cc.setdefault(k,Counter())[REFS[t][i]]+=1
            maps.append((cols,{k:min(c,key=lambda x:(-c[x],x)) for k,c in cc.items()}))
        saved=pred.loc[pred.project.eq(o)&pred.group.eq('Lookup')&pred.task.eq(t)].set_index('sample_id')
        for i in ids([o]):
            for cols,mm in maps:
                k=tuple(features.loc[i,cols]) if cols else ()
                if k in mm:check(f'Lookup OOF modal-set replay {o}/{t}/{i}',set(mm[k])==saved.at[i,'p']);break
    # Quantity x fixed price reconciliation and common-support WAPE/Bias.
    lines=read('cost_line_ledger');complete=lines.loc[lines.line_complete]
    check('Every priced line equals quantity times fixed UnitPrice',close(complete.provisional_cost,complete.quantity*complete.UnitPrice),f'{len(complete)} complete lines')
    prices=read('price_policy').set_index(['task','PrCode'])
    check('All priced lines use one fixed price row',all(r.PriceRowId==prices.loc[(r.task,r.PrCode),'PriceRowId'] and close(r.UnitPrice,prices.loc[(r.task,r.PrCode),'UnitPrice']) for r in complete.itertuples()))
    check('Identical quantities across prediction and reference branches',lines.groupby(['sample_id','task']).quantity.nunique(dropna=True).le(1).all())
    unique_q=lines[['sample_id','task','quantity']].drop_duplicates(['sample_id','task'])
    quantity_ok=True
    for r in unique_q.itertuples():
        row=D.loc[r.sample_id];v=float(row['Volume']);h=float(row['Bounding Box Height']);l=float(row['Bounding Box Length']);w=float(row['Bounding Box Width'])
        q=v/(h/1000) if r.task in ('Floor','Ceiling') else 2*(l+w)/1000 if r.task=='SkirtingBoard' else 2*(l+w)*h/1000000
        quantity_ok &= close(q,r.quantity)
    check('All quantities independently recomputed from raw geometry',quantity_ok)
    slots=read('cost_space_task_ledger');sums=complete.groupby(['sample_id','group','task']).provisional_cost.sum()
    slot_ok=True
    for r in slots.loc[slots.complete].itertuples():
        expected=0 if r.no_products else sums.get((r.sample_id,r.group,r.task),np.nan)
        slot_ok &= close(expected,r.provisional_cost)
    check('Every complete slot amount equals its saved line ledger',slot_ok)
    check('Incomplete slot amounts retained as missing',slots.loc[~slots.complete,'provisional_cost'].isna().all())
    amounts=read('cost_paired_common_support');costs=read('rq2_by_project')
    check('Primary support is exactly the intersection of three branches',np.array_equal(amounts.common_primary,amounts[['G1-SL-opt','G2','REFERENCE']].notna().all(axis=1)))
    for r in costs.loc[costs.task.ne('SpaceTotal')].itertuples():
        flag='common_primary' if r.support=='primary_common' else 'common_all_five'
        z=amounts.loc[amounts.project.eq(r.project)&amounts.task.eq(r.task)&amounts[flag]]
        a=z[r.group].to_numpy();b=z.REFERENCE.to_numpy();den=np.abs(b).sum()
        w=np.abs(a-b).sum()/den if den else np.nan;bias=(a-b).sum()/b.sum() if b.sum() else np.nan
        check(f'RQ2 independent WAPE/Bias {r.project}/{r.group}/{r.task}/{r.support}',len(z)==r.common_priced_n and close([w,bias],[r.WAPE,r.bias]))
    for r in costs.loc[costs.task.eq('SpaceTotal')].itertuples():
        flag='common_primary' if r.support=='primary_common' else 'common_all_five'
        block=amounts.loc[amounts.project.eq(r.project)]
        count=block.groupby('sample_id').agg(n=('task','size'),all_priced=(flag,'all'))
        eligible=count.index[count.n.eq(4)&count.all_priced]
        z=block.loc[block.sample_id.isin(eligible)].groupby('sample_id')[[r.group,'REFERENCE']].sum()
        a=z[r.group].to_numpy();b=z.REFERENCE.to_numpy();den=np.abs(b).sum()
        w=np.abs(a-b).sum()/den if den else np.nan;bias=(a-b).sum()/b.sum() if b.sum() else np.nan
        check(f'RQ2 supplementary space-total reconciliation {r.project}/{r.group}/{r.support}',len(z)==r.common_priced_n and close([w,bias],[r.WAPE,r.bias]))
    corrections=read('rq3_by_project')
    for r in corrections.itertuples():
        z=pred.loc[pred.project.eq(r.project)&pred.group.eq(r.group)&pred.task.eq(r.task)&pred.reference_status.ne('unknown_missing')]
        inserts=sum(len({v for v in a-b if v.startswith('Pr_')}) for a,b in zip(z.y,z.p))
        deletes=sum(len({v for v in b-a if v.startswith('Pr_')}) for a,b in zip(z.y,z.p))
        bad=sum(a!=b for a,b in zip(z.y,z.p))
        check(f'RQ3 actual Pr corrections {r.project}/{r.group}/{r.task}',[inserts,deletes,bad]==[r.product_insertions,r.product_deletions,r.correction_sets] and close(bad/len(z),r.correction_fraction))
        no='No_Pr_'+r.task
        false_absence=sum(no not in a and no in b for a,b in zip(z.y,z.p));false_presence=sum(no in a and no not in b for a,b in zip(z.y,z.p))
        check(f'No_Pr states kept separate from actual Pr corrections {r.project}/{r.group}/{r.task}',[false_absence,false_presence]==[r.No_Pr_false_absence,r.No_Pr_false_presence])
    case=json.loads((ROOT/'case_selection.json').read_text(encoding='utf-8'))
    eligible=amounts.groupby('sample_id').common_all_five.all()
    if eligible.any():check('Case follows recorded completeness-first minimum-ID rule',case['sample_id']==int(eligible.index[eligible].min()))
    case_rows=read('case_four_task_ledger');check('Case includes five groups times four categories',len(case_rows)==20 and case_rows.task.nunique()==4)
    check('Case amount differences reconcile',close(case_rows.amount_difference,case_rows.predicted_amount-case_rows.reference_amount))
    # Audit figure inputs by exact table hashes and SVG validity.
    figures=json.loads((ROOT/'figure_sources.json').read_text(encoding='utf-8'))
    for f in figures:
        tree=ET.parse(ROOT/f['figure']);check('SVG well-formed '+f['figure'],tree.getroot().tag.endswith('svg') and len(list(tree.getroot()))>1)
        check('Figure CSV provenance '+f['figure'],all(sha256((T/(n+'.csv')).read_bytes()).hexdigest()==h for n,h in f['source_tables'].items()))
    # Saved Excel values must match each authoritative CSV intermediate.
    import openpyxl
    book=openpyxl.load_workbook(ROOT/'LOPO8_Summary.xlsx',read_only=True,data_only=True)
    payload=json.loads((T/'workbook_data.json').read_text(encoding='utf-8'))
    for item in payload:
        sh=book[item['name']];header=[c.value for c in next(sh.iter_rows(min_row=4,max_row=4,max_col=len(item['columns'])))]
        check('Excel header '+item['name'],header==item['columns'])
        actual_rows=list(sh.iter_rows(min_row=5,max_row=4+len(item['rows']),max_col=len(item['columns']),values_only=True))
        ok=True
        for a,b in zip(actual_rows,item['rows']):
            for x,y in zip(a,b):
                if y is None:ok &= x is None or x==''
                elif isinstance(y,(float,int)) and not isinstance(y,bool):ok &= isinstance(x,(float,int)) and close(x,y)
                else:ok &= str(x)==str(y)
        check('Excel complete value reconciliation '+item['name'],ok and len(actual_rows)==len(item['rows']))
    book.close()
    check('Missing building-scale fields explicitly marked',read('dataset_projects').building_height.eq('NOT_PROVIDED').all())
    print(f'{len(checks)} checks passed.',flush=True)

if __name__=='__main__':
    try:main()
    finally:
        pd.DataFrame(checks).to_csv(ROOT/'verification_results.csv',index=False,encoding='utf-8-sig')
        (ROOT/'verification_summary.json').write_text(json.dumps(dict(passed=sum(c['passed'] for c in checks),
            failed=sum(not c['passed'] for c in checks),all_passed=bool(checks) and all(c['passed'] for c in checks)),indent=2),encoding='utf-8')
