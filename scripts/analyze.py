"""Paper tables from the saved, outer-heldout space predictions only."""
from pathlib import Path
from collections import Counter
from itertools import product
from hashlib import sha256
import json,sys
import numpy as np
import pandas as pd
from run_lopo import ROOT,D,REFS,STATUS,FRAMES,PROJECTS,GROUPS,TASKS,SEM,UNKNOWN,ids,csv,js
from experiment_core import product_metrics,semantic_metrics,absent
from cost_analysis import build_price_policy,cost_set,cost_metric,quantity
from src.price_matcher import load_price_book

T=ROOT/'tables'
def read(name):return pd.read_csv(T/f'{name}.csv',keep_default_na=False,encoding='utf-8-sig')
def actual(labels):return {v for v in labels if v.startswith('Pr_')}

def dataset():
    projects=[];geometry=[];missing=[];labels=[];cards=[];unseen=[];statuses=[]
    scale_fields=[c for c in D if any(s in c.lower() for s in ('building area','gross floor','building height','storey count','number of floor'))]
    for p in PROJECTS:
        ix=ids([p]);d=D.loc[ix]
        projects.append(dict(project=p,n_spaces=len(ix),observed_storeys=d.Storey.nunique(),
            storey_values=js(sorted(d.Storey.unique())),building_scale_fields=js(scale_fields) if scale_fields else 'NOT_PROVIDED',
            total_building_floor_area='NOT_PROVIDED',building_height='NOT_PROVIDED',building_total_storeys='NOT_PROVIDED',
            note='Observed storeys describe supplied space records; they are not building total storeys.'))
        for feature,frame in FRAMES.items():
            for col in frame:
                x=frame.loc[ix,col].replace([np.inf,-np.inf],np.nan)
                missing.append(dict(project=p,feature_set=feature,feature=col,n=len(x),missing=int(x.isna().sum()),missing_rate=x.isna().mean()))
        for i in ix:
            geometry.append(dict(sample_id=int(i),project=p,**FRAMES['All'].loc[i].to_dict()))
        for task in SEM:
            cc=Counter(d.loc[d[task].ne(UNKNOWN),task])
            labels.extend(dict(project=p,label_type='SL' if task=='SL' else 'Ss',task=task,label=k,frequency=v) for k,v in cc.items())
        for task in TASKS:
            cc=Counter(v for i in ix for v in REFS[task][i])
            labels.extend(dict(project=p,label_type='Pr',task=task,label=k,frequency=v) for k,v in cc.items())
            known=[i for i in ix if STATUS[task][i]!='unknown_missing']
            card=[len(actual(REFS[task][i])) for i in known]
            cards.append(dict(project=p,task=task,n=len(ix),n_known=len(known),unique_Pr=len([x for x in cc if x.startswith('Pr_')]),
                unique_Pr_including_absence=len(cc),unique_Ss=d.loc[d[f'Ss_{task}'].ne(UNKNOWN),f'Ss_{task}'].nunique(),
                unique_SL=d.loc[d.SL.ne(UNKNOWN),'SL'].nunique(),mean_product_cardinality=np.mean(card) if card else np.nan,
                max_product_cardinality=max(card,default=0),zero_product_count=sum(x==0 for x in card),
                zero_product_rate=np.mean(np.array(card)==0) if card else np.nan,
                unknown_Pr_count=len(ix)-len(known)))
            for i in ix:statuses.append(dict(sample_id=int(i),project=p,task=task,reference_status=STATUS[task][i],
                product_cardinality=len(actual(REFS[task][i])),reference_labels=js(REFS[task][i])))
            seen={v for i in ids(set(PROJECTS)-{p}) for v in REFS[task][i]}
            testlabels={v for i in ix for v in REFS[task][i]};new=testlabels-seen
            tokens=[v for i in known for v in REFS[task][i] if v.startswith('Pr_')]
            novel=sum(v not in seen for v in tokens)
            unseen.append(dict(outer_project=p,task=task,n_test=len(ix),n_known=len(known),
                unseen_Pr_count=sum(x.startswith('Pr_') for x in new),unseen_Pr_labels=js(sorted(x for x in new if x.startswith('Pr_'))),
                unseen_all_labels=js(sorted(new)),test_Pr_label_count=sum(x.startswith('Pr_') for x in testlabels),
                unseen_label_fraction=sum(x.startswith('Pr_') for x in new)/max(1,sum(x.startswith('Pr_') for x in testlabels)),
                unseen_Pr_occurrences=novel,test_Pr_occurrences=len(tokens),unseen_Pr_occurrence_rate=novel/max(1,len(tokens)),
                spaces_with_unseen_labels=sum(bool(set(REFS[task][i])-seen) for i in known),
                space_unseen_rate=np.mean([bool(set(REFS[task][i])-seen) for i in known]) if known else np.nan))
    for rows,name in [(projects,'dataset_projects'),(geometry,'geometry_values'),(missing,'feature_missingness'),
        (labels,'label_frequencies'),(cards,'label_cardinality'),(unseen,'unseen_coverage'),(statuses,'reference_status')]:csv(rows,name)
    f=pd.DataFrame(labels).groupby(['label_type','task','label'],as_index=False).frequency.sum()
    csv(f,'label_frequencies_all')

def rq1(pred):
    rows=[];details=[];four=[]
    for p in PROJECTS:
        for task in TASKS:
            sub=pred.loc[pred.project.eq(p)&pred.task.eq(task)]
            train_domain={v for i in ids(set(PROJECTS)-{p}) for v in REFS[task][i]}
            test_domain={v for i in ids([p]) for v in REFS[task][i]}
            for scope in ('all_labels','seen_subset'):
                domain=sorted(train_domain|test_domain) if scope=='all_labels' else sorted(train_domain)
                for g in GROUPS:
                    z=sub.loc[sub.group.eq(g)&sub.reference_status.ne('unknown_missing')]
                    if scope=='seen_subset':z=z.loc[z.seen_label_subset]
                    if len(z):
                        m,dd=product_metrics(z.y.tolist(),z.p.tolist(),domain)
                        for j,c in enumerate(domain):details.append(dict(project=p,group=g,task=task,scope=scope,label=c,**{k:float(v[j]) for k,v in dd.items()}))
                    else:m=dict(n=0,exact_match=np.nan,macro_f1=np.nan,jaccard=np.nan)
                    rows.append(dict(project=p,group=g,task=task,scope=scope,macro_domain=js(domain),**m))
        for g in GROUPS:
            z=pred.loc[pred.project.eq(p)&pred.group.eq(g)]
            z=z.groupby('sample_id').agg(known=('reference_status',lambda s:(s!='unknown_missing').all()),
                    n=('task','size'),correct=('exact_correct','all'))
            z=z.loc[z.known&z.n.eq(4)]
            four.append(dict(project=p,group=g,n=len(z),correct=int(z.correct.sum()),all_four_accuracy=z.correct.mean()))
    rows=pd.DataFrame(rows);csv(rows,'rq1_by_project');csv(details,'rq1_per_label')
    numeric=[c for c in rows.select_dtypes('number').columns if c!='n']
    eq=rows.groupby(['group','task','scope'])[numeric].mean().reset_index();eq['aggregation']='eight projects equal weight'
    eq['projects']=8;eq['total_n']=rows.groupby(['group','task','scope'])['n'].sum().to_numpy();csv(eq,'rq1_equal_project_mean')
    csv(four,'all_four_by_project')
    f=pd.DataFrame(four).groupby('group',as_index=False).agg(all_four_accuracy=('all_four_accuracy','mean'),total_n=('n','sum'));csv(f,'all_four_equal_mean')
    # Main inference is over projects, not space-level pseudo-replicates.
    deltas=[];inference=[];draws=[]
    for scope in ('all_labels','seen_subset'):
        for metric in ('exact_match','macro_f1','jaccard'):
            stats=[]
            for task in TASKS:
                z=rows.loc[rows.scope.eq(scope)&rows.task.eq(task)].pivot(index='project',columns='group',values=metric).reindex(PROJECTS)
                delta=(z.G2-z['G1-SL-opt']).to_numpy();ok=np.isfinite(delta);delta=delta[ok]
                for p,a,b in zip(np.array(PROJECTS)[ok],z.loc[ok,'G2'],z.loc[ok,'G1-SL-opt']):
                    deltas.append(dict(project=p,task=task,scope=scope,metric=metric,G2=a,G1_SL_opt=b,difference=a-b))
                rng=np.random.default_rng(42);boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1)
                draws.extend(dict(scope=scope,metric=metric,task=task,replicate=i,mean_difference=v) for i,v in enumerate(boot))
                signs=np.array(list(product((-1,1),repeat=len(delta))))
                null=(signs*delta).mean(axis=1)
                pvalue=np.mean(np.abs(null)>=abs(delta.mean())-1e-15)
                stats.append(dict(task=task,scope=scope,metric=metric,n_projects=len(delta),mean_difference=delta.mean(),
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),p_raw=pvalue,
                    test='exploratory exact two-sided paired sign-flip',bootstrap_seed=42,bootstrap_repetitions=10000))
            order=np.argsort([s['p_raw'] for s in stats]);running=0
            for rank,j in enumerate(order):
                running=max(running,(4-rank)*stats[j]['p_raw']);stats[j]['p_holm']=min(1,running)
            inference.extend(stats)
    csv(deltas,'rq1_paired_differences');csv(inference,'rq1_paired_inference');csv(draws,'bootstrap_draws')
    # First stage includes only fully heldout predictions, with unseen true codes.
    stage=read('stage1_predictions');ss=[];conf=[]
    for p in PROJECTS:
        for task in SEM:
            z=stage.loc[stage.project.eq(p)&stage.task.eq(task)&stage.truth.ne(UNKNOWN)]
            domain=sorted(set(D[task])-{UNKNOWN});m,_=semantic_metrics(z.truth.to_numpy(),z.prediction.to_numpy(),domain)
            ss.append(dict(project=p,task=task,**m))
            cc=z.groupby(['truth','prediction']).size()
            conf.extend(dict(project=p,task=task,truth=a,prediction=b,n=int(n)) for (a,b),n in cc.items())
    csv(ss,'stage1_by_project');csv(conf,'stage1_confusion')
    ssdf=pd.DataFrame(ss);equal=ssdf.drop(columns=['n']).groupby('task',as_index=False).mean(numeric_only=True)
    equal['total_n']=equal.task.map(ssdf.groupby('task').n.sum());equal['projects']=8
    csv(equal,'stage1_equal_mean')

def rq2(pred):
    book=load_price_book(ROOT/'inputs/pr_unitprice_public.xlsx')
    if book.empty or not book.UnitPrice.gt(0).any():
        raise ValueError('The public price workbook contains masked prices. Supply authorized positive numeric prices locally before cost analysis.')
    policy=build_price_policy(book,T)
    slots=[];lines=[];reasons=[]
    for r in pred.itertuples():
        slot,ls=cost_set(r.sample_id,D.loc[r.sample_id],r.task,r.p,'prediction',policy,r.group,r.project)
        slots.append(slot);lines.extend(ls)
    for r in pred.loc[pred.group.eq('G2')].itertuples():
        slot,ls=cost_set(r.sample_id,D.loc[r.sample_id],r.task,r.y,r.reference_status,policy,'REFERENCE',r.project)
        slots.append(slot);lines.extend(ls)
    slots=pd.DataFrame(slots);lines=pd.DataFrame(lines)
    # One deterministic mutually exclusive primary exclusion reason plus detail flags.
    line_groups={k:v for k,v in lines.groupby(['sample_id','group','task'],sort=False)}
    empty=lines.iloc[:0]
    for r in slots.itertuples():
        z=line_groups.get((r.sample_id,r.group,r.task),empty)
        flags=[]
        if r.reference_status=='unknown_missing':flags.append('unknown_reference')
        if len(z):
            if z.mapping_status.eq('no_eligible_price').any():flags.append('no_eligible_price')
            if z.quantity.isna().any():flags.append('invalid_geometry')
            if z.duplicate_billing_item.any():flags.append('duplicate_billing_item')
        primary='complete' if r.complete else flags[0] if flags else 'unresolved'
        reasons.append(dict(project=r.project,sample_id=r.sample_id,group=r.group,task=r.task,complete=r.complete,
                            primary_reason=primary,all_reasons=js(flags)))
    csv(slots,'cost_space_task_ledger');csv(lines,'cost_line_ledger');csv(reasons,'cost_exclusion_detail')
    rr=pd.DataFrame(reasons);coverage=rr.groupby(['project','task','group','primary_reason']).size().rename('n').reset_index()
    coverage['total_n']=coverage.groupby(['project','task','group']).n.transform('sum');coverage['fraction']=coverage.n/coverage.total_n
    csv(coverage,'cost_exclusion_reasons')
    cover=slots.groupby(['project','group','task'],as_index=False).agg(total_n=('complete','size'),computable_n=('complete','sum'),
            product_items=('items','sum'),priced_items=('priced_items','sum'),ambiguous_items=('ambiguous_items','sum'))
    cover['pricing_coverage']=cover.computable_n/cover.total_n;csv(cover,'cost_coverage')
    paired=slots.pivot(index=['sample_id','project','task'],columns='group',values='provisional_cost').reset_index()
    paired['common_primary']=paired[['G1-SL-opt','G2','REFERENCE']].notna().all(axis=1)
    paired['common_all_five']=paired[[*GROUPS,'REFERENCE']].notna().all(axis=1)
    csv(paired,'cost_paired_common_support')
    rows=[]
    for p in PROJECTS:
        block=paired.loc[paired.project.eq(p)]
        for scope,groups in [('primary_common',('G1-SL-opt','G2')),('all_five_common',GROUPS)]:
            flag='common_primary' if scope=='primary_common' else 'common_all_five'
            for task in (*TASKS,'SpaceTotal'):
                if task=='SpaceTotal':
                    complete=block.groupby('sample_id')[flag].agg(['all','size']);ix=complete.index[complete['all']&complete['size'].eq(4)]
                    z=block.loc[block.sample_id.isin(ix)].groupby('sample_id')[[*GROUPS,'REFERENCE']].sum();nall=block.sample_id.nunique()
                else:z=block.loc[block.task.eq(task)&block[flag]];nall=int(block.task.eq(task).sum())
                for g in groups:
                    m=cost_metric(z[g],z.REFERENCE)
                    rows.append(dict(project=p,group=g,task=task,support=scope,common_priced_n=len(z),total_n=nall,
                        pricing_coverage=len(z)/nall if nall else np.nan,excluded_n=nall-len(z),
                        metric_status='no_common_priced_samples' if not len(z) else 'zero_reference_total' if m['reference_cost']==0 else 'defined',**m))
    rows=pd.DataFrame(rows);csv(rows,'rq2_by_project')
    equal=rows.groupby(['group','task','support'],as_index=False).agg(WAPE=('WAPE','mean'),bias=('bias','mean'),
            WAPE_defined_projects=('WAPE','count'),bias_defined_projects=('bias','count'),
            pricing_coverage=('pricing_coverage','mean'),common_priced_n=('common_priced_n','sum'),excluded_n=('excluded_n','sum'))
    equal['aggregation']='equal-project mean of defined metrics; counts summed';csv(equal,'rq2_equal_project_mean')
    return policy,slots,lines,paired

def rq3(pred,policy,slots,lines,paired):
    z=pred.loc[pred.reference_status.ne('unknown_missing')].copy()
    z['needs_correction']=~z.exact_correct;z['insert_n']=z.insert_products.map(lambda x:len(json.loads(x)))
    z['delete_n']=z.delete_products.map(lambda x:len(json.loads(x)))
    z['No_Pr_false_absence']=z.prediction_no_pr&~z.reference_no_pr
    z['No_Pr_false_presence']=~z.prediction_no_pr&z.reference_no_pr
    csv(z.drop(columns=['y','p']),'correction_detail')
    rr=z.groupby(['project','group','task'],as_index=False).agg(evaluated_n=('sample_id','size'),
        correction_sets=('needs_correction','sum'),product_insertions=('insert_n','sum'),product_deletions=('delete_n','sum'),
        No_Pr_false_absence=('No_Pr_false_absence','sum'),No_Pr_false_presence=('No_Pr_false_presence','sum'))
    rr['correction_fraction']=rr.correction_sets/rr.evaluated_n;csv(rr,'rq3_by_project')
    overall=rr.groupby(['group','task'],as_index=False).agg(evaluated_n=('evaluated_n','sum'),correction_sets=('correction_sets','sum'),
        product_insertions=('product_insertions','sum'),product_deletions=('product_deletions','sum'),
        No_Pr_false_absence=('No_Pr_false_absence','sum'),No_Pr_false_presence=('No_Pr_false_presence','sum'),
        equal_project_correction_fraction=('correction_fraction','mean'))
    overall['pooled_correction_fraction']=overall.correction_sets/overall.evaluated_n;csv(overall,'rq3_overall')
    # Fixed deterministic completeness-first rule; no outcome or improvement ranking.
    available=paired.groupby('sample_id').agg(all_common=('common_all_five','all'),n=('task','size'))
    good=available.index[available.all_common&available.n.eq(4)]
    if not len(good):
        good=available.index;rule='No all-five fully-priced case exists; smallest sample_id among full heldout spaces, unresolved values retained.'
    else:rule='Smallest immutable zero-based source sample_id among heldout spaces with all four tasks jointly priceable for all five groups and reference. No performance-based ranking.'
    sid=int(min(good));case=pred.loc[pred.sample_id.eq(sid)];rows=[];changes=[]
    for r in case.itertuples():
        q,formula,qs=quantity(D.loc[sid],r.task)
        a=slots.loc[slots.sample_id.eq(sid)&slots.task.eq(r.task)&slots.group.eq('REFERENCE')].iloc[0]
        b=slots.loc[slots.sample_id.eq(sid)&slots.task.eq(r.task)&slots.group.eq(r.group)].iloc[0]
        rows.append(dict(sample_id=sid,project=r.project,Guid=r.Guid,LongName=r.LongName,Storey=r.Storey,group=r.group,task=r.task,
            reference_Pr=r.truth,predicted_Pr=r.prediction,insert_products=r.insert_products,delete_products=r.delete_products,
            quantity=q,quantity_formula=formula,quantity_unit='m' if r.task=='SkirtingBoard' else 'm²',
            reference_price_rows=js([policy[(r.task,p)]['PriceRowId'] for p in actual(r.y) if (r.task,p) in policy]),
            predicted_price_rows=js([policy[(r.task,p)]['PriceRowId'] for p in actual(r.p) if (r.task,p) in policy]),
            reference_amount=a.provisional_cost,predicted_amount=b.provisional_cost,
            amount_difference=b.provisional_cost-a.provisional_cost))
        for pr in sorted(actual(r.y)|actual(r.p)):
            ref=pr in actual(r.y);prediction=pr in actual(r.p);p=policy.get((r.task,pr),{})
            changes.append(dict(sample_id=sid,project=r.project,task=r.task,group=r.group,PrCode=pr,in_reference=ref,in_prediction=prediction,
                correction='insert' if ref and not prediction else 'delete' if prediction and not ref else 'retain',
                quantity=q,PriceRowId=p.get('PriceRowId','NOT_AVAILABLE'),UnitPrice=p.get('UnitPrice',np.nan),
                reference_amount=q*p['UnitPrice'] if p and ref else 0 if not ref else np.nan,
                predicted_amount=q*p['UnitPrice'] if p and prediction else 0 if not prediction else np.nan))
    csv(rows,'case_four_task_ledger');csv(changes,'case_product_line_ledger')
    csv(lines.loc[lines.sample_id.eq(sid)],'case_original_cost_lines')
    (ROOT/'case_selection.json').write_text(js(dict(sample_id=sid,project=D.at[sid,'Project'],rule=rule,
        eligible_count=len(good),no_manual_selection=True)),encoding='utf-8')

def lookup_summary():
    r=read('lookup_routes');rows=[];levels=('condition','Ss','SL','SL_L2','SL_L1','global')
    for (p,t),z in r.groupby(['project','task']):
        for depth,level in enumerate(levels):
            n=int(z.level.eq(level).sum());reached=int(z.fallback_depth.ge(depth).sum())
            rows.append(dict(project=p,task=t,level=level,fallback_depth=depth,total_n=len(z),matched_n=n,
                match_fraction=n/len(z),reached_n=reached,fallback_n=reached-n,
                conditional_hit=n/reached if reached else np.nan,
                conditional_fallback_fraction=(reached-n)/reached if reached else np.nan,
                fallback_fraction_total=(reached-n)/len(z)))
    csv(rows,'lookup_diagnostics')

def make_workbook_data():
    names=['rq1_equal_project_mean','rq1_by_project','rq1_paired_inference','rq1_paired_differences',
        'rq2_equal_project_mean','rq2_by_project','rq3_overall','rq3_by_project','case_four_task_ledger',
        'case_product_line_ledger','dataset_projects','feature_missingness','label_cardinality','unseen_coverage',
        'stage1_equal_mean','stage1_by_project','stage1_confusion','all_four_equal_mean','all_four_by_project','selected_models',
        'label_frequencies_all','label_frequencies','permutation_importance',
        'lookup_diagnostics','cost_coverage','cost_exclusion_reasons','price_policy','outer_assignments']
    # JSON retains numeric cell types; CSVs remain the authoritative calculation source.
    payload=[]
    for name in names:
        frame=pd.read_csv(T/f'{name}.csv',encoding='utf-8-sig',keep_default_na=False,na_values=[''])
        payload.append(dict(name=name[:31],source=f'tables/{name}.csv',columns=frame.columns.tolist(),
            rows=json.loads(frame.astype(object).where(frame.notna(),None).to_json(orient='values',force_ascii=False,double_precision=15))))
    (ROOT/'tables/workbook_data.json').write_text(js(payload),encoding='utf-8')

if __name__=='__main__':
    dataset();p=read('product_predictions');p['y']=p.truth.map(lambda s:tuple(json.loads(s)));p['p']=p.prediction.map(lambda s:tuple(json.loads(s)))
    for col in ('exact_correct','seen_label_subset','reference_no_pr','prediction_no_pr'):
        p[col]=p[col].map(lambda x:x is True or str(x).lower()=='true')
    rq1(p);policy,slots,lines,paired=rq2(p);rq3(p,policy,slots,lines,paired);lookup_summary();make_workbook_data()
    print('Analysis tables complete.',flush=True)
