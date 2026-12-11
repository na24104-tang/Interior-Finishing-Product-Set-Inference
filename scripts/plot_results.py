"""Every figure reads saved actual CSV tables. No model fitting or synthetic data."""
from pathlib import Path
from hashlib import sha256
import json,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT=Path(__file__).resolve().parents[1];T=ROOT/'tables';F=ROOT/'figures'
PROJECTS=list('ABCDEGHJ');TASKS=['Ceiling','Floor','SkirtingBoard','WallCovering']
NAMES=dict(Ceiling='Ceiling',Floor='Floor',SkirtingBoard='Skirting board',WallCovering='Wall covering')
GROUPS=['G1','G1-SL-opt','G2','G4','Lookup'];COLORS=['#8195A5','#D89441','#267B9C','#608B55','#AF7094']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'svg.fonttype':'none','axes.titleweight':'bold','legend.frameon':False})
manifest=[];used={}
def read(name):
    p=T/f'{name}.csv';used[name]=sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p,encoding='utf-8-sig',keep_default_na=False,na_values=[''])
def save(fig,name,sources):
    fig.savefig(F/f'{name}.svg',bbox_inches='tight')
    preview=ROOT/'logs/figure_previews';preview.mkdir(parents=True,exist_ok=True)
    fig.savefig(preview/f'{name}.png',dpi=85,bbox_inches='tight')
    plt.close(fig)
    manifest.append(dict(figure=f'figures/{name}.svg',source_tables={k:used[k] for k in sources}))
def axes(nr,nc,**kw):return plt.subplots(nr,nc,layout='constrained',**kw)
def title(ax,t):ax.set_title(NAMES.get(t,t))

def dataset_plots():
    d=read('dataset_projects');fig,ax=axes(1,1,figsize=(8,4));ax.bar(d.project,d.n_spaces,color='#267B9C')
    for i,n in enumerate(d.n_spaces):ax.text(i,n+8,str(n),ha='center')
    ax.set(xlabel='Project',ylabel='Number of spaces',ylim=(0,d.n_spaces.max()*1.15))
    save(fig,'01_project_sample_counts',['dataset_projects'])
    d=read('geometry_values');features=['Area max','Area total','Volume','Bounding Box Height','Bounding Box Length','Bounding Box Width']
    fig,aa=axes(2,3,figsize=(15,8))
    for ax,c in zip(aa.flat,features):
        values=[d.loc[d.project.eq(p),c].dropna().to_numpy() for p in PROJECTS]
        ax.boxplot(values,tick_labels=PROJECTS,showfliers=True,flierprops=dict(markersize=1,alpha=.25))
        ax.set(title=c,xlabel='Project',ylabel='Source value');ax.set_yscale('symlog',linthresh=1)
    save(fig,'02_geometry_distributions',['geometry_values'])
    d=read('label_frequencies_all');fig,aa=axes(1,3,figsize=(14,4))
    for ax,typ in zip(aa,['SL','Ss','Pr']):
        z=d.loc[d.label_type.eq(typ)]
        if typ=='SL':
            a=np.sort(z.frequency)[::-1];ax.plot(np.arange(1,len(a)+1),a,label='Full SL',color='#267B9C')
        else:
            for task in TASKS:
                a=np.sort(z.loc[z.task.eq(task if typ=='Pr' else 'Ss_'+task),'frequency'])[::-1]
                ax.plot(np.arange(1,len(a)+1),a,label=NAMES[task])
        ax.set(title=typ+' label frequency',xlabel='Frequency rank',ylabel='Observed occurrences',yscale='log');ax.legend(fontsize=8)
    save(fig,'03_label_long_tail',['label_frequencies_all'])
    d=read('reference_status');d=d.loc[d.reference_status.ne('unknown_missing')];fig,aa=axes(2,2,figsize=(11,7))
    for ax,task in zip(aa.flat,TASKS):
        z=d.loc[d.task.eq(task)];ct=pd.crosstab(z.project,z.product_cardinality).reindex(PROJECTS,fill_value=0)
        bottom=np.zeros(8)
        for c in ct:
            a=ct[c].to_numpy()/ct.sum(axis=1).to_numpy();ax.bar(PROJECTS,a,bottom=bottom,label=str(c));bottom+=a
        title(ax,task);ax.set(xlabel='Project',ylabel='Fraction of known sets',ylim=(0,1))
    handles,legends=aa.flat[1].get_legend_handles_labels()
    fig.legend(handles,legends,title='Pr cardinality',loc='upper center',bbox_to_anchor=(.5,1.07),ncol=5,fontsize=9)
    save(fig,'04_product_label_cardinality',['reference_status'])
    d=read('label_cardinality');fig,aa=axes(1,3,figsize=(14,4))
    for ax,col,lab in zip(aa,['unique_SL','unique_Ss','unique_Pr'],['SL vocabulary','Ss vocabulary','Pr vocabulary (actual products)']):
        for task in TASKS:
            z=d.loc[d.task.eq(task)].set_index('project').reindex(PROJECTS)
            if col=='unique_SL' and task!='Ceiling':continue
            ax.plot(PROJECTS,z[col],marker='o',ms=3,label='Full SL' if col=='unique_SL' else NAMES[task])
        ax.set(title=lab,xlabel='Project',ylabel='Number of distinct labels');ax.legend(fontsize=8)
    save(fig,'04b_label_vocabulary_cardinality',['label_cardinality'])
    d=read('unseen_coverage');fig,aa=axes(1,2,figsize=(13,4))
    for ax,metric,lab in zip(aa,['space_unseen_rate','unseen_Pr_occurrence_rate'],['Spaces containing unseen labels','Unseen Pr occurrences']):
        for j,t in enumerate(TASKS):
            z=d.loc[d.task.eq(t)].set_index('outer_project').reindex(PROJECTS)
            ax.bar(np.arange(8)+(j-1.5)*.2,z[metric],width=.2,label=NAMES[t])
        ax.set_xticks(range(8),PROJECTS);ax.set(xlabel='Heldout project',ylabel='Fraction',title=lab,ylim=(0,1));ax.legend(fontsize=8)
    save(fig,'05_unseen_Pr_coverage',['unseen_coverage'])

def process_plots():
    d=read('outer_assignments');m=d.assign(code=d.role.eq('test').astype(int)).pivot(index='outer_project',columns='project',values='code').reindex(index=PROJECTS,columns=PROJECTS)
    fig,ax=axes(1,1,figsize=(7,6));ax.imshow(m,cmap=ListedColormap(['#E4EBEF','#267B9C']),vmin=0,vmax=1)
    for i in range(8):
        for j in range(8):ax.text(j,i,'Test' if i==j else 'Develop',ha='center',va='center',fontsize=8,color='white' if i==j else '#344454')
    ax.set_xticks(range(8),PROJECTS);ax.set_yticks(range(8),PROJECTS);ax.set(xlabel='Data project',ylabel='Outer heldout project')
    save(fig,'06_LOPO_train_test_matrix',['outer_assignments'])
    d=read('lookup_diagnostics');levels=['condition','Ss','SL','SL_L2','SL_L1','global'];fig,aa=axes(2,2,figsize=(12,8))
    for ax,t in zip(aa.flat,TASKS):
        z=d.loc[d.task.eq(t)].pivot(index='project',columns='level',values='match_fraction').reindex(PROJECTS)
        bottom=np.zeros(8)
        for j,level in enumerate(levels):
            a=z[level].fillna(0);ax.bar(PROJECTS,a,bottom=bottom,label=level);bottom+=a
        title(ax,t);ax.set(xlabel='Heldout project',ylabel='Fraction of predictions',ylim=(0,1))
    handles,legends=aa.flat[0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='upper center',bbox_to_anchor=(.5,1.04),ncol=6,fontsize=9)
    save(fig,'07_lookup_hit_and_fallback',['lookup_diagnostics'])
    d=read('cost_exclusion_reasons');fig,aa=axes(2,2,figsize=(13,8));gs=GROUPS+['REFERENCE']
    reasons=['complete','unknown_reference','no_eligible_price','invalid_geometry','duplicate_billing_item','unresolved']
    colors=['#608B55','#9F9F9F','#D89441','#B55D54','#AF7094','#43576D']
    for ax,t in zip(aa.flat,TASKS):
        z=d.loc[d.task.eq(t)].groupby(['group','primary_reason']).n.sum().unstack(fill_value=0).reindex(gs,fill_value=0)
        total=z.sum(axis=1);bottom=np.zeros(len(gs))
        for reason,col in zip(reasons,colors):
            a=z[reason]/total if reason in z else np.zeros(len(gs))
            ax.bar(gs,a,bottom=bottom,label=reason.replace('_',' '),color=col);bottom+=a
        title(ax,t);ax.set(ylabel='Fraction of space-task slots',ylim=(0,1));ax.tick_params(axis='x',rotation=30)
    handles,legends=aa.flat[0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='upper center',bbox_to_anchor=(.5,1.06),ncol=3,fontsize=8)
    save(fig,'08_pricing_coverage_exclusions',['cost_exclusion_reasons'])

def model_plots():
    d=read('selected_models');codes=[];texts=[];labels=[]
    family_codes={f:i for i,f in enumerate(['RF','ExtraTrees','CatBoost','LightGBM'])}
    palette=ListedColormap(['#DDE6ED','#E7DDC8','#DBE9D6','#ECDDEB'])
    for g in ['G1','G1-SL-opt','G2']:
        for task in TASKS:
            z=d.loc[d.group.eq(g)&d.task.eq(task)].set_index('outer_project').reindex(PROJECTS)
            cc=[];tt=[]
            for r in z.itertuples():
                cc.append(family_codes[r.family]);h='argmax' if pd.isna(r.threshold) else f'{r.threshold:.2f}'
                tt.append(f'{r.family} / {r.variant}\n{r.feature} / {r.transform}\n{r.weight}\nt={h}')
            codes.append(cc);texts.append(tt);labels.append(g+' / '+NAMES[task])
    fig,ax=axes(1,1,figsize=(18,14));ax.imshow(codes,cmap=palette,vmin=-.5,vmax=3.5,aspect='auto')
    for i in range(12):
        for j in range(8):ax.text(j,i,texts[i][j],ha='center',va='center',fontsize=8)
    ax.set_xticks(range(8),PROJECTS);ax.set_yticks(range(12),labels);ax.set(xlabel='Heldout project',ylabel='Independently selected product configuration')
    save(fig,'09_selected_model_configurations',['selected_models'])
    z=d.loc[d.group.eq('Stage1')];targets=['SL']+['Ss_'+t for t in TASKS]
    fig,ax=axes(1,1,figsize=(17,6))
    vals=[];labels=[]
    for target in targets:
        block=z.loc[z.task.eq(target)].set_index('outer_project').reindex(PROJECTS)
        vals.append([family_codes[r.family] for r in block.itertuples()]);labels.append(target)
    ax.imshow(vals,cmap=palette,vmin=-.5,vmax=3.5,aspect='auto')
    for i,target in enumerate(targets):
        block=z.loc[z.task.eq(target)].set_index('outer_project').reindex(PROJECTS)
        for j,r in enumerate(block.itertuples()):
            ax.text(j,i,f'{r.family} / {r.variant}\n{r.feature} / {r.transform}\n{r.weight}',ha='center',va='center',fontsize=8)
    ax.set_xticks(range(8),PROJECTS);ax.set_yticks(range(5),labels);ax.set(xlabel='Heldout project',ylabel='Selected first-stage configuration')
    save(fig,'09b_stage1_model_configurations',['selected_models'])
    d=read('stage1_confusion')
    for task in ['SL']+['Ss_'+t for t in TASKS]:
        z=d.loc[d.task.eq(task)].groupby(['truth','prediction']).n.sum().unstack(fill_value=0)
        labels=sorted(set(z.index)|set(z.columns));z=z.reindex(index=labels,columns=labels,fill_value=0)
        raw=z.to_numpy();norm=raw/np.maximum(raw.sum(axis=1,keepdims=True),1)
        side=max(7,len(labels)*.38);fig,ax=axes(1,1,figsize=(side+1,side))
        im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues');fig.colorbar(im,ax=ax,shrink=.7,label='Fraction within reference class')
        ax.set_xticks(range(len(labels)),labels,rotation=90,fontsize=7);ax.set_yticks(range(len(labels)),labels,fontsize=7)
        if len(labels)<=26:
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if raw[i,j]:ax.text(j,i,str(raw[i,j]),ha='center',va='center',fontsize=6,color='white' if norm[i,j]>.6 else '#26394A')
        ax.set(xlabel='Predicted label',ylabel='Reference label',title=task+' outer-heldout confusion (counts; row-normalized color)')
        save(fig,'10_confusion_'+task,['stage1_confusion'])
    d=read('permutation_importance');fig,aa=axes(2,2,figsize=(12,7));features=['Spatial fields','Known prefixes','Predicted semantics']
    for ax,t in zip(aa.flat,TASKS):
        z=d.loc[d.task.eq(t)].groupby(['outer_project','feature_group']).importance.mean().unstack().reindex(PROJECTS)
        for j,feat in enumerate(features):
            vals=z[feat];ax.scatter(np.repeat(j,len(vals)),vals,color='#8195A5',s=12,alpha=.7)
            ax.plot([j-.22,j+.22],[vals.mean()]*2,color='#267B9C',lw=3)
        ax.axhline(0,color='#AAAAAA',lw=.8);ax.set_xticks(range(3),features,rotation=12);title(ax,t)
        ax.set(ylabel='Decrease in set exact match',xlabel='Jointly permuted input group')
    save(fig,'11_G2_grouped_permutation_importance',['permutation_importance'])

def results_plots():
    d=read('rq1_equal_project_mean');d=d.loc[d.scope.eq('all_labels')];metrics=['exact_match','macro_f1','jaccard']
    fig,aa=axes(4,3,figsize=(15,14))
    for row,t in enumerate(TASKS):
        z=d.loc[d.task.eq(t)].set_index('group').reindex(GROUPS)
        for col,m in enumerate(metrics):
            ax=aa[row,col];ax.bar(GROUPS,z[m],color=COLORS);ax.set_ylim(0,1)
            ax.set_title(NAMES[t]+' / '+m.replace('_',' ').title());ax.set_ylabel('Eight-project equal mean');ax.tick_params(axis='x',rotation=30)
    save(fig,'12_five_group_product_performance',['rq1_equal_project_mean'])
    delta=read('rq1_paired_differences');stats=read('rq1_paired_inference')
    for m in metrics:
        fig,aa=axes(2,2,figsize=(12,9))
        for ax,t in zip(aa.flat,TASKS):
            z=delta.loc[delta.scope.eq('all_labels')&delta.task.eq(t)&delta.metric.eq(m)].set_index('project').reindex(PROJECTS)
            s=stats.loc[stats.scope.eq('all_labels')&stats.task.eq(t)&stats.metric.eq(m)].iloc[0]
            ax.scatter(z.difference,np.arange(8),color='#267B9C',s=28)
            ax.errorbar(s.mean_difference,8,xerr=[[max(0,s.mean_difference-s.ci_low)],[max(0,s.ci_high-s.mean_difference)]],fmt='D',color='#D89441',capsize=4)
            ax.axvline(0,color='#AAAAAA',lw=.8);ax.set_yticks(range(9),PROJECTS+['Equal mean']);ax.invert_yaxis()
            ax.set(xlabel='G2 minus G1-SL-opt: '+m.replace('_',' '),title=NAMES[t]+f' (Holm p={s.p_holm:.3f})')
        save(fig,'13_paired_differences_'+m,['rq1_paired_differences','rq1_paired_inference'])
    d=read('rq2_equal_project_mean');fig,aa=axes(1,2,figsize=(12,4.5))
    for ax,m in zip(aa,['WAPE','bias']):
        for j,g in enumerate(['G1-SL-opt','G2']):
            z=d.loc[d.group.eq(g)&d.support.eq('primary_common')].set_index('task').reindex(TASKS)
            ax.bar(np.arange(4)+(j-.5)*.32,z[m],width=.32,label=g,color=COLORS[j+1])
        ax.set_xticks(range(4),[NAMES[t] for t in TASKS],rotation=15);ax.set(ylabel=m,xlabel='Product category',title='Common priceable support');ax.legend()
        ax.axhline(0,color='#AAAAAA',lw=.7)
    save(fig,'14_provisional_WAPE_Bias',['rq2_equal_project_mean'])
    d=read('rq3_overall');fig,aa=axes(2,2,figsize=(12,8))
    for ax,t in zip(aa.flat,TASKS):
        z=d.loc[d.task.eq(t)].set_index('group').reindex(GROUPS)
        ax.bar(np.arange(5)-.18,z.product_insertions,width=.36,label='Insert reference Pr',color='#267B9C')
        ax.bar(np.arange(5)+.18,z.product_deletions,width=.36,label='Delete predicted Pr',color='#D89441')
        ax.set_xticks(range(5),GROUPS,rotation=25);title(ax,t);ax.set(ylabel='Actual Pr correction count');ax.legend(fontsize=8)
    save(fig,'15_product_insertions_deletions',['rq3_overall'])
    d=read('all_four_equal_mean').set_index('group').reindex(GROUPS);fig,ax=axes(1,1,figsize=(8,4))
    ax.bar(GROUPS,d.all_four_accuracy,color=COLORS);ax.set(ylabel='Eight-project equal mean',ylim=(0,1),title='All four product sets simultaneously correct')
    save(fig,'16_all_four_room_accuracy',['all_four_equal_mean'])

if __name__=='__main__':
    F.mkdir(exist_ok=True);dataset_plots();process_plots();model_plots();results_plots()
    (ROOT/'figure_sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(manifest)} SVG figures generated from CSV tables.',flush=True)
