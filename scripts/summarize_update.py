"""Export the declared candidate area and compare rerun metrics with supplied results."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import pandas as pd
from run_lopo import ROOT,grid,SEM_CONFIGS,config,TASKS

def main():
    rows=[]
    for stage,task,candidates in [('Stage1','SL / Ss',SEM_CONFIGS)]+[('Product',t,grid(t)) for t in TASKS]:
        for c in candidates:
            rows.append(dict(stage=stage,task=task,**config(c),
                task_rule='Single for SkirtingBoard; BR for other product tasks' if stage=='Product' else 'Single for all SL/Ss targets'))
    pd.DataFrame(rows).to_csv(ROOT/'tables/candidate_grid.csv',index=False,encoding='utf-8-sig')
    selected=pd.read_csv(ROOT/'tables/selected_models.csv',keep_default_na=False)
    selected.groupby(['group','task','family']).size().rename('selected_outer_folds').reset_index().to_csv(
        ROOT/'tables/selected_family_counts.csv',index=False,encoding='utf-8-sig')
    print('Candidate grid and selected-family counts saved.')

if __name__=='__main__':main()
