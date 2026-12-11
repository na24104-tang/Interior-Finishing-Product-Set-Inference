"""Traceable provisional costing, with common support and unresolved values explicit.

These are reference-label-derived costs, NOT measured quantities or real quotations.
The median-row policy is a deterministic experimental price scenario, not an
assertion that the space's specification can be inferred from the Pr label.
"""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
from src.price_matcher import load_price_book, price_candidates

ROOT=Path(__file__).resolve().parent
CATEGORIES=dict(Ceiling='天井',Floor='床',SkirtingBoard='巾木',WallCovering='内壁')
GROUPS=['G1','G2','G3','G4']
def csv(d,p):d.to_csv(p,index=False,encoding='utf-8-sig')

def quantity(row,task):
    vals={k:pd.to_numeric(row[k],errors='coerce') for k in ['Volume','Bounding Box Height','Bounding Box Length','Bounding Box Width']}
    h,l,w=vals['Bounding Box Height']/1000,vals['Bounding Box Length']/1000,vals['Bounding Box Width']/1000
    formula='V/(H/1000)' if task in ['Floor','Ceiling'] else '2*(L+W)/1000' if task=='SkirtingBoard' else '2*(L+W)*H/1000000'
    needed=[vals['Volume'],h] if task in ['Floor','Ceiling'] else [l,w] if task=='SkirtingBoard' else [l,w,h]
    if any(not np.isfinite(v) or v<=0 for v in needed):return np.nan,formula,'invalid_geometry'
    q=vals['Volume']/h if task in ['Floor','Ceiling'] else 2*(l+w) if task=='SkirtingBoard' else 2*(l+w)*h
    return float(q),formula,'proxy_geometry_requires_confirmation'

def build_price_policy(book,out):
    records=[]
    for task,cat in CATEGORIES.items():
        prs=sorted(set(book.loc[book.Sheet.eq('内装构件')&book.PriceCategory.eq(cat),'PrCode']))
        for pr in prs:
            pool=price_candidates(book,pr,dict(ObjectKind='Space',ProductCategory=task))
            unit='m' if task=='SkirtingBoard' else 'm²'
            ok=pool.loc[pool.NormalizedUnit.eq(unit)&pool.UnitPrice.gt(0)].copy()
            if ok.empty:continue
            median=float(ok.UnitPrice.median());ok['distance']=(ok.UnitPrice-median).abs()
            pick=ok.sort_values(['distance','PriceRowId'],kind='stable').iloc[0]
            records.append(dict(task=task,PrCode=pr,candidate_count=len(pool),eligible_count=len(ok),
                PriceRowId=pick.PriceRowId,PriceItemCode=pick.PriceItemCode,ProductName=pick.ProductName,
                Specification=pick.Specification,UnitPrice=float(pick.UnitPrice),unit=unit,
                min_price=float(ok.UnitPrice.min()),max_price=float(ok.UnitPrice.max()),
                candidate_rows=json.dumps(pool.PriceRowId.tolist(),ensure_ascii=False),
                policy='Nearest observed price to median; tie by PriceRowId; no target/cost fitting',
                specification_status='unverified; multiple candidates' if len(ok)>1 else 'unverified; unique eligible candidate'))
    frame=pd.DataFrame(records);csv(frame,out/'price_policy.csv');csv(book,out/'normalized_price_book.csv')
    return {(r['task'],r['PrCode']):r for r in records}

def cost_set(sid,row,task,labels,status,policy,group,dataset):
    q,formula,qs=quantity(row,task);unit='m' if task=='SkirtingBoard' else 'm²'
    actual=sorted(p for p in labels if p.startswith('Pr_'))
    common=dict(dataset=dataset,sample_id=sid,project=row.Project,group=group,task=task)
    if status=='unknown_missing' or not labels:
        return dict(**common,reference_status=status,complete=False,provisional_cost=np.nan,available_subtotal=0.,
            no_products=False,items=0,priced_items=0,ambiguous_items=0,unresolved_items=1,quantity_review_slots=0),[]
    if not actual:
        return dict(**common,reference_status=status,complete=True,provisional_cost=0.,available_subtotal=0.,
            no_products=True,items=0,priced_items=0,ambiguous_items=0,unresolved_items=0,quantity_review_slots=0),[]
    lines=[]
    for pr in actual:
        p=policy.get((task,pr));ok=p is not None and np.isfinite(q)
        line=dict(**common,PrCode=pr,quantity=q,quantity_unit=unit,quantity_formula=formula,quantity_status=qs,
            mapping_status='eligible_policy_candidate' if p else 'no_eligible_price',
            price_confirmation_required=bool(p),quantity_confirmation_required=True,
            duplicate_billing_item=False,line_complete=ok,
            provisional_cost=q*p['UnitPrice'] if ok else np.nan,
            low_scenario_cost=q*p['min_price'] if ok else np.nan,
            high_scenario_cost=q*p['max_price'] if ok else np.nan)
        if p:line.update({k:p[k] for k in ['PriceRowId','PriceItemCode','Specification','UnitPrice','eligible_count','candidate_rows']})
        lines.append(line)
    # Repeated Pr cells were deduplicated by set decoding. Distinct Pr mapping to
    # the same nonblank bill item within a space/category is unresolved, not summed.
    codes=[z.get('PriceItemCode','') for z in lines]
    collisions={c for c in codes if c and codes.count(c)>1}
    for z in lines:
        if z.get('PriceItemCode','') in collisions:
            z.update(duplicate_billing_item=True,line_complete=False,provisional_cost=np.nan,
                low_scenario_cost=np.nan,high_scenario_cost=np.nan,mapping_status='duplicate_billing_item_requires_assembly_rule')
    complete=all(z['line_complete'] for z in lines)
    subtotal=sum(z['provisional_cost'] for z in lines if z['line_complete'])
    return dict(**common,reference_status=status,complete=complete,provisional_cost=subtotal if complete else np.nan,
        available_subtotal=subtotal,no_products=False,items=len(lines),priced_items=sum(z['line_complete'] for z in lines),
        ambiguous_items=sum(z.get('eligible_count',0)>1 for z in lines),unresolved_items=sum(not z['line_complete'] for z in lines),
        quantity_review_slots=1),lines

def cost_metric(p,r):
    if not len(p):return dict(predicted_cost=np.nan,reference_cost=np.nan,signed_difference=np.nan,bias=np.nan,WAPE=np.nan)
    denom=float(np.abs(r).sum());err=float((p-r).sum())
    return dict(predicted_cost=float(p.sum()),reference_cost=float(r.sum()),signed_difference=err,
        bias=err/float(r.sum()) if r.sum()!=0 else np.nan,WAPE=float(np.abs(p-r).sum())/denom if denom else np.nan)

def run_costs(data,products,out,price_path):
    policy=build_price_policy(load_price_book(price_path),out)
    slots=[];lines=[]
    for _,r in products.iterrows():
        sid=int(r.sample_id);row=data.iloc[sid]
        slot,detail=cost_set(sid,row,r.task,set(json.loads(r.prediction)),'prediction',policy,r.group,r.dataset)
        slots.append(slot);lines.extend(detail)
    for _,r in products.loc[products.group.eq('G3')].iterrows():
        sid=int(r.sample_id);row=data.iloc[sid]
        slot,detail=cost_set(sid,row,r.task,set(json.loads(r.truth)),r.reference_status,policy,'REFERENCE',r.dataset)
        slots.append(slot);lines.extend(detail)
    slots=pd.DataFrame(slots);lines=pd.DataFrame(lines)
    csv(slots,out/'cost_space_task_ledger.csv');csv(lines,out/'cost_line_ledger.csv')
    csv(lines.loc[~lines.line_complete],out/'unresolved_cost_items.csv')
    pair=slots.pivot(index=['dataset','sample_id','project','task'],columns='group',values='provisional_cost').reset_index()
    pair['common_support']=pair[GROUPS+['REFERENCE']].notna().all(axis=1)
    # All groups and reference use identical sample-task support for all main cost comparisons.
    csv(pair,out/'cost_paired_common_support.csv')
    summary=[]
    for dataset,part in pair.groupby('dataset',sort=False):
        for task in list(CATEGORIES)+['TOTAL']:
            sub=part if task=='TOTAL' else part.loc[part.task.eq(task)]
            use=sub.loc[sub.common_support].copy()
            for g in GROUPS:
                if task=='TOTAL':
                    # Total main table requires all four categories of a space to be on common support.
                    valid=part.groupby('sample_id').common_support.agg(['all','count'])
                    ids=valid.index[valid['all']&valid['count'].eq(4)]
                    v=part.loc[part.sample_id.isin(ids)].groupby('sample_id')[GROUPS+['REFERENCE']].sum()
                    metrics=cost_metric(v[g],v.REFERENCE);n=len(v);denom=part.sample_id.nunique()
                    item=part.loc[part.sample_id.isin(ids)]
                    metrics['space_task_WAPE']=cost_metric(item[g],item.REFERENCE)['WAPE']
                else:
                    metrics=cost_metric(use[g],use.REFERENCE);n=len(use);denom=len(sub)
                    metrics['space_task_WAPE']=metrics['WAPE']
                summary.append(dict(dataset=dataset,group=g,task=task,paired_n=n,total_n=denom,
                    support_fraction=n/denom if denom else np.nan,excluded_n=denom-n,**metrics,
                    real_quote_cost=np.nan,real_quote_bias=np.nan,real_quote_WAPE=np.nan,
                    reference_basis='Reference labels + same provisional price/quantity policy; not real quote'))
    csv(pd.DataFrame(summary),out/'cost_results.csv')
    # Actual available output and missing coverage, without treating unresolved as zero.
    coverage=slots.groupby(['dataset','group','task'],sort=False).agg(slots=('complete','size'),
        computable_slots=('complete','sum'),explicit_absence_slots=('no_products','sum'),
        product_items=('items','sum'),priced_items=('priced_items','sum'),unresolved_items=('unresolved_items','sum'),
        ambiguous_items=('ambiguous_items','sum'),quantity_review_slots=('quantity_review_slots','sum'),
        available_provisional_subtotal=('available_subtotal','sum')).reset_index()
    coverage['fully_confirmed_cost_slots']=0
    coverage['unknown_currency_or_price_date']=True
    csv(coverage,out/'cost_coverage_review.csv')
    # Retrospective correction counts: an effort proxy, not observed human time savings.
    review=products.loc[products.reference_status.ne('unknown_missing')].copy()
    review['set_needs_correction']=~review.exact_correct.astype(bool)
    review['product_deletions']=review.extra_products.map(lambda s:len(json.loads(s)))
    review['product_insertions']=review.missing_products.map(lambda s:len(json.loads(s)))
    rr=review.groupby(['dataset','group','task']).agg(evaluated_slots=('sample_id','size'),
        incorrect_sets=('set_needs_correction','sum'),product_insertions=('product_insertions','sum'),product_deletions=('product_deletions','sum')).reset_index()
    rr['set_correction_fraction']=rr.incorrect_sets/rr.evaluated_slots
    rr['observed_manual_minutes']=np.nan;rr['observed_time_saving']=np.nan
    csv(rr,out/'review_correction_proxy.csv')
    # Real quotation and human study remain explicitly empty by user request.
    csv(pd.DataFrame(columns=['sample_id','project','task','quote_item','measured_quantity','unit','quoted_unit_price','quoted_amount','quote_source']),out/'real_quote_reference_NOT_AVAILABLE.csv')
    csv(pd.DataFrame(columns=['reviewer','case_id','workflow','minutes','result_quality','adjudication']),out/'manual_workflow_NOT_MEASURED.csv')
