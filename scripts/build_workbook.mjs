import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const data=JSON.parse(await fs.readFile(path.join(root,'tables/workbook_data.json'),'utf8'));
const wb=Workbook.create();
const readme=wb.worksheets.add('ReadMe');readme.showGridLines=false;readme.tabColor='#A6A6A6';
const notes=[
 ['SL5 eight-project LOPO update',''],
 ['Primary contrast','G2 versus independently selected G1-SL-opt'],
 ['Projects','A, B, C, D, E, G, H, J; one outer test per project'],
 ['RQ1 mean','Equal weight for each of the eight projects; unseen Pr retained in all_labels'],
 ['Macro-F1 domain','Fixed union of development and test reference labels per task; no test labels used for fitting or selection'],
 ['seen_subset','Keep spaces whose complete reference set is contained in the outer development vocabulary'],
 ['Inference','10,000 paired project bootstrap resamples, seed 42; exact two-sided sign-flip; Holm across four categories per metric'],
 ['RQ2 main support','G1-SL-opt, G2 and REFERENCE all fully priceable in the same space-task slot'],
 ['Amount basis','Inherited geometry proxy and fixed observed price row nearest the eligible median; not real quoted cost'],
 ['Missing values','Blank numerical metrics are undefined, e.g. zero reference cost denominator; NOT_PROVIDED means source field absent'],
 ['G4','Frozen fitted G2, preprocessing and threshold; replace test SL/Ss with reference codes'],
 ['Corrections','Insertions/deletions count Pr_ products only; No_Pr state errors are reported separately'],
 ['Case rule','Smallest source sample_id among fully heldout spaces priceable for all four tasks and all five groups plus reference'],
 ['Recalculation','Run analyze.py then plot_results.py from saved product_predictions.csv; verify_results.py checks independent reconciliation'],
 ['Source','Public source release; input templates contain no dataset rows or actual unit-price values. Local results require authorized inputs.'],
 ['Table','Authoritative CSV source']
];
for(const t of data)notes.push([t.name,t.source]);
notes.push(['Candidate search','RF, ExtraTrees, CatBoost, LightGBM; 24 stage-one and 48 product candidates. Product grid includes All/noXYZ/Shape/Relative/Shape+Storey, Raw/Log, A/B and None/SqrtBalanced/Balanced weights. Predeclared fractional grid; full details in protocol.json.']);
readme.getRangeByIndexes(0,0,notes.length,2).values=notes;
readme.getRangeByIndexes(0,0,notes.length,2).format.font={name:'Arial',size:10};
readme.getRange(`A1:B1`).format.font={name:'Arial',size:14,bold:true};
readme.getRange(`A2:A${notes.length}`).format.columnWidth=31;
readme.getRange(`B2:B${notes.length}`).format.columnWidth=115;
readme.getRange(`B2:B${notes.length}`).format.wrapText=true;
readme.getRange(`A1:B${notes.length}`).format.rowHeight=30;
readme.getRange('A5:B10').format.rowHeight=43;
readme.getRange(`A${notes.length}:B${notes.length}`).format.rowHeight=70;
readme.getRange('A16:B16').format.fill='#243D52';readme.getRange('A16:B16').format.font={color:'#FFFFFF',bold:true};
let checks=[];
for(const t of data){
 const sh=wb.worksheets.add(t.name);sh.showGridLines=false;
 const cols=t.columns.length,rows=t.rows.length;
 sh.getRange('A2').values=[[t.name.replaceAll('_',' ')]];
 sh.getRange('A2').format.font={name:'Arial',size:14,bold:true};
 sh.getRangeByIndexes(3,0,1,cols).values=[t.columns];
 if(rows)sh.getRangeByIndexes(4,0,rows,cols).values=t.rows;
 const used=sh.getRangeByIndexes(3,0,rows+1,cols);used.format.font={name:'Arial',size:10};
 used.format.rowHeight=22;used.format.columnWidth=18;used.format.verticalAlignment='center';
 const head=sh.getRangeByIndexes(3,0,1,cols);head.format.fill='#243D52';head.format.font={name:'Arial',size:10,bold:true,color:'#FFFFFF'};
 head.format.wrapText=true;head.format.rowHeight=48;head.format.horizontalAlignment='center';
 const widths=[],wrapColumns=[];
 const displayLength=v=>typeof v==='string'?Array.from(v).reduce((n,c)=>n+(/[\u2E80-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uFF00-\uFFEF]/.test(c)?2:1),0):0;
 for(let j=0;j<cols;j++){
   const name=t.columns[j];const body=sh.getRangeByIndexes(4,j,Math.max(1,rows),1);
   if(/rate|fraction|accuracy|exact_match|macro_f1|jaccard|WAPE|bias|ci_low|ci_high|difference|p_raw|p_holm|^G2$|^G1_SL_opt$|baseline_exact|permuted_exact|^importance$|^quantity$/.test(name))body.setNumberFormat('0.0000');
   else if(t.rows.some(r=>typeof r[j]==='number'))body.setNumberFormat(t.rows.filter(r=>r[j]!==null).every(r=>Number.isInteger(r[j]))?'#,##0':'#,##0.00');
   if(/^(n|total_n|paired_n|projects|.*_projects|n_|.*_count|.*_sets|.*_insertions|.*_deletions|.*_items|sample_id|.*_n|.*_support)$/.test(name))body.setNumberFormat('#,##0');
   let width=/task|group|scope|candidate|feature|source|project|^label$|^truth$|^prediction$/.test(name)?30:18;
   let wrapped=false;
   if(/macro_domain|parameters|price_rows|Pr$|products|storey_values|building_scale_fields|note|candidate$|labels$|candidate_rows/.test(name)){
      width=60;wrapped=true;
   }
   const maxText=Math.max(0,...t.rows.map(r=>displayLength(r[j])));
   if(maxText>width-2){width=Math.min(70,Math.max(width,maxText+3));wrapped=wrapped||maxText>width-3;}
   widths[j]=width;wrapColumns[j]=wrapped;
   sh.getRangeByIndexes(3,j,rows+1,1).format.columnWidth=width;body.format.wrapText=wrapped;
 }
 for(let i=0;i<rows;i++){
   const heights=t.rows[i].map((v,j)=>wrapColumns[j]?Math.ceil(displayLength(v)/Math.max(1,widths[j]-7))*16+12:22);
   sh.getRangeByIndexes(4+i,0,1,cols).format.rowHeight=Math.max(22,...heights);
 }
 sh.freezePanes.freezeRows(4);sh.freezePanes.freezeColumns(1);
 if(t.name.startsWith('rq'))sh.tabColor='#243D52';
 checks.push({sheet:t.name,rows,cols});
}
wb.recalculate();
await fs.mkdir(path.join(root,'logs/workbook_previews'),{recursive:true});
function column(n){let s='';for(;n;n=Math.floor((n-1)/26))s=String.fromCharCode(65+(n-1)%26)+s;return s;}
for(const name of ['ReadMe',...data.map(x=>x.name)]){
 const sh=wb.worksheets.getItem(name);const cols=name==='ReadMe'?2:data.find(t=>t.name===name).columns.length;
 const lastRow=name==='ReadMe'?16:Math.min(12,(data.find(t=>t.name===name)?.rows.length??10)+4);
 const preview=await wb.render({sheetName:name,range:`A1:${column(cols)}${lastRow}`,scale:1,format:'png'});
 await fs.writeFile(path.join(root,'logs/workbook_previews',name+'.png'),new Uint8Array(await preview.arrayBuffer()));
}
const inspection=await wb.inspect({kind:'table',range:'rq1_equal_project_mean!A4:J12',include:'values,formulas',tableMaxRows:9,tableMaxCols:10,maxChars:3500});
await fs.writeFile(path.join(root,'logs/workbook_inspection.ndjson'),inspection.ndjson);
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:50},summary:'Formula error scan'});
await fs.writeFile(path.join(root,'logs/workbook_errors.ndjson'),errors.ndjson);
await fs.writeFile(path.join(root,'logs/workbook_sheet_shapes.json'),JSON.stringify(checks,null,2));
const out=await SpreadsheetFile.exportXlsx(wb);await out.save(path.join(root,'LOPO8_Summary.xlsx'));
console.log('Workbook exported with '+checks.length+' result sheets plus ReadMe.');
