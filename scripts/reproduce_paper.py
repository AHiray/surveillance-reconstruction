"""Rebuild paper figures/tables from bundled measured summaries; no model or network."""
from pathlib import Path
import os, json, hashlib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
E=ROOT/'evidence';P=ROOT/'paper';(P/'figures').mkdir(parents=True,exist_ok=True)
def one(df,**kw):
 for k,v in kw.items():df=df[df[k].eq(v)]
 if len(df)!=1:raise ValueError(f'Expected one row: {kw}, found {len(df)}')
 return df.iloc[0]
def check_inputs():
 manifest=json.loads((E/'manifest.json').read_text())
 for name,sha in manifest['files'].items():
  if hashlib.sha256((E/name).read_bytes()).hexdigest()!=sha:raise ValueError(f'Evidence changed: {name}')
check_inputs()
m=pd.read_csv(E/'original/mae_summary.csv');r=pd.read_csv(E/'original/surveillance_summary.csv')
fig,axes=plt.subplots(1,3,figsize=(7,2.15),layout='constrained',sharey=True)
colors={'fgr':'#c07429','equal4':'#969696','kalman_level':'#277f72'}
labels={'fgr':'FGR','equal4':'Equal four','kalman_level':'Local-level Kalman'}
for ax,(dataset,title) in zip(axes,[('cdc','CDC: selected sites'),('stanford','San José: one series'),('swiss','Swiss plants')]):
 base={'dataset':dataset,'cohort':'all','horizon':14,'lag':0}
 for method in colors:
  values=[100*(one(m,**base,scenario=s,method=method).site_macro_mae/one(m,**base,scenario=s,method='missing').site_macro_mae-1) for s in ['native','weekly','outage']]
  ax.plot(range(3),values,'o-',color=colors[method],label=labels[method],ms=3,lw=1.2)
 ax.axhline(0,color='black',ls='--',lw=.8);ax.set_xticks(range(3),['Native','Weekly','Outage'],fontsize=7);ax.set_title(title,fontsize=8);ax.grid(axis='y',alpha=.15);ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=7)
axes[0].set_ylabel('MAE change vs raw Chronos (%)',fontsize=7)
handles,ls=axes[0].get_legend_handles_labels();fig.legend(handles,ls,loc='outside lower center',ncol=3,fontsize=7,frameon=False)
fig.savefig(P/'figures/sparsity.pdf',bbox_inches='tight');fig.savefig(P/'figures/sparsity.png',dpi=190,bbox_inches='tight');plt.close(fig)
cm=pd.read_csv(E/'oregon/mae_summary.csv');cr=pd.read_csv(E/'oregon/surveillance_summary.csv')
methods=[('chronos_missing','Raw Chronos'),('fgr4','FGR'),('kalman','Local-level Kalman'),('utility_diverse','Utility-selected blend'),('shrunk_unique','Shrinkage blend')]
lines=[r'\begin{table}[t]',r'\caption{Oregon weekly evaluation: fourteen-day forecasts, zero assumed lag. Lower MAE/FPR and higher sensitivity are preferable. Methods use their frozen fitted thresholds; this is not a matched-FPR comparison.}',r'\label{tab:oregon}',r'\centering\small',r'\begin{tabular}{lrrr}',r'\toprule',r'Method & MAE & Sens. (\%) & FPR (\%) \\',r'\midrule']
for method,label in methods:
 a=one(cm,dataset='cdc',scenario='weekly',method=method);b=one(cr,dataset='cdc',scenario='weekly',method=method,rule='calibrated')
 lines.append(f'{label} & {a.site_macro_mae:.3f} & {100*b.sensitivity:.1f} & {100*b.fpr:.1f} '+r'\\')
lines +=[r'\bottomrule',r'\end{tabular}',r'\end{table}'];(P/'oregon_table.tex').write_text('\n'.join(lines)+'\n')
# Detailed original horizons; all original summary rows remain in evidence CSVs.
lines=[r'\section{Original FGR forecast horizons}',r'These use 256-day input histories and zero reporting lag. Sensitivity/FPR use a common forecast ratio of 1.25. Each horizon uses its eligible observations; labels differ by horizon and sampling condition.',r'\begin{center}\small\begin{tabular}{llrrrr}\toprule',r'Source & Sampling & Ahead (days) & MAE & Sens. (\%) & FPR (\%) \\ \midrule']
for dataset,label in [('cdc','CDC'),('stanford',r'San Jos\'e'),('swiss','Swiss')]:
 for scenario in ['native','weekly','outage']:
  for h in [7,14]:
   base=dict(dataset=dataset,scenario=scenario,cohort='all',lag=0,horizon=h,method='fgr')
   a=one(m,**base);b=one(r,**base,threshold=.25)
   lines.append(f'{label} & {scenario} & {h} & {a.site_macro_mae:.4f} & {100*b.site_macro_sensitivity:.2f} & {100*b.site_macro_false_positive_rate:.2f} '+r'\\')
lines +=[r'\bottomrule\end{tabular}\end{center}',r'\section{Input-history sensitivity}',r'These are fourteen-day forecasts only, with zero lag and fixed method parameters and alert thresholds. All four lengths, including 256 days, are retained. Common-date comparisons exclude dates unsupported by any length; availability is reported separately.']
c=pd.read_csv(E/'context/summaries.csv')
for cohort,dataset,label in [('original','cdc','Original CDC'),('original','stanford',r'San Jos\'e'),('original','swiss','Swiss'),('oregon','cdc','Oregon')]:
 lines +=[f'\\subsection{{{label}: weekly sampling}}',r'\begin{center}\small\begin{tabular}{lrrrr}\toprule',r'Method & Past days & MAE & Sens. (\%) & FPR (\%) \\ \midrule']
 for method,name in [('chronos_missing','Raw Chronos'),('fgr4','FGR'),('kalman','Kalman'),('utility_diverse','Utility blend')]:
  for days in [28,56,112,256]:
   a=one(c,cohort=cohort,dataset=dataset,scenario='weekly',method=method,context_days=days,sample='common')
   lines.append(f'{name} & {days} & {a.mae:.4f} & {100*a.cal_sensitivity:.2f} & {100*a.cal_fpr:.2f} '+r'\\')
 lines +=[r'\bottomrule\end{tabular}\end{center}']
(P/'supplement_tables.tex').write_text('\n'.join(lines)+'\n')
print('Rebuilt figures and tables from verified evidence; no fitting or inference.')
import runpy
runpy.run_path(str(ROOT/'scripts/site_results.py'),run_name='__main__')
