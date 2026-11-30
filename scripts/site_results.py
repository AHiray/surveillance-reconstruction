"""Describe every eligible original test site; no fitting or new inference."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=ROOT/'paper'
METHODS={'chronos_missing':'Raw Chronos','equal4':'Equal four','fgr4':'FGR','kalman':'Kalman','utility_diverse':'Utility blend','shrunk_unique':'Shrinkage blend'}
p=pd.read_csv(ROOT/'evidence/context/per_site.csv')
p=p[(p.context_days==256)&p['sample'].eq('all_available')&p.cohort.eq('original')]
rows=[]
for (ds,sc),g in p.groupby(['dataset','scenario']):
 b=g[g.method.eq('chronos_missing')].set_index('stream_id').mae
 for method,name in METHODS.items():
  a=g[g.method.eq(method)].set_index('stream_id')
  assert a.index.is_unique
  q=pd.concat([a.mae,b],axis=1,keys=['method','baseline']).dropna()
  rows.append(dict(dataset=ds,scenario=sc,method=method,mae=a.mae.mean(),sensitivity=a.cal_sensitivity.mean(),fpr=a.cal_fpr.mean(),error_sites=a.mae.notna().sum(),paired_sites=len(q),wins=int((q.method<q.baseline-1e-12).sum()),sensitivity_sites=a.cal_sensitivity.notna().sum(),fpr_sites=a.cal_fpr.notna().sum()))
r=pd.DataFrame(rows);r.to_csv(ROOT/'evidence/context/site_comparison_derived.csv',index=False)
lines=[r'\begin{table}[t]',r'\caption{Original test sites: weekly sampling, fourteen days ahead, 256-day history. Mean absolute error on each source\textquotesingle s log scale; lower is better. All eligible sites are included (15 CDC, one San Jos\'e, ten Swiss). Later-method comparisons are exploratory.}',r'\centering\small\begin{tabular}{lrrr}\toprule',r'Method & CDC & San Jos\'e & Swiss \\ \midrule']
for m,n in METHODS.items():
 vals=[r[(r.dataset==ds)&(r.scenario=='weekly')&(r.method==m)].iloc[0].mae for ds in ['cdc','stanford','swiss']]
 lines.append(n+' & '+' & '.join(f'{v:.3f}' for v in vals)+r' \\')
lines +=[r'\bottomrule\end{tabular}\label{tab:all}\end{table}'];(P/'all_sites_table.tex').write_text('\n'.join(lines))
fig,axes=plt.subplots(1,3,figsize=(7,2.35),layout='constrained')
ms=list(METHODS)[1:]
for ax,ds,title in zip(axes,['cdc','stanford','swiss'],['CDC: 15 sites','San José: one site','Swiss: 10 sites']):
 g=p[p.dataset.eq(ds)&p.scenario.eq('weekly')];b=g[g.method.eq('chronos_missing')].set_index('stream_id').mae
 for i,m in enumerate(ms):
  a=g[g.method.eq(m)].set_index('stream_id').mae;q=pd.concat([a,b],axis=1,keys=['a','b']).dropna();v=100*(q.a/q.b-1)
  ax.scatter(v,np.full(len(v),i)+np.linspace(-.14,.14,len(v)),s=15,alpha=.7,color='#267d83')
 ax.axvline(0,color='black',lw=.7,ls='--');ax.set_title(title,fontsize=9);ax.set_yticks(range(len(ms)),[METHODS[m] for m in ms] if ds=='cdc' else []);ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.tick_params(labelsize=8);ax.set_xlabel('MAE change (%)',fontsize=8)
fig.savefig(P/'figures/sites.pdf');plt.close(fig)
lines=[r'\section{All original sites: methods and sampling conditions}',r'The following descriptive results use every available 256-day-history test origin, rather than the four-history common-date subset. They cover all eligible original sites; these data had already been inspected. Alert thresholds are the frozen fitted thresholds of the later-method replay, and may differ from the original common-threshold FGR tables. Error and alert support differ: only sites with evaluable positive/negative labels contribute to sensitivity/FPR. Site-win counts compare MAE against raw Chronos, with ties excluded. They are descriptive, not independent significance tests.']
for ds,title in [('cdc','CDC'),('stanford',r'San Jos\'e'),('swiss','Swiss')]:
 lines +=[r'\subsection{'+title+'}',r'\begin{center}\small\begin{tabular}{llrrrr}\toprule',r'Sampling & Method & MAE & Sens. (\%) & FPR (\%) & Wins/sites \\ \midrule']
 for sc in ['native','weekly','outage']:
  for m,n in METHODS.items():
   a=r[(r.dataset==ds)&(r.scenario==sc)&(r.method==m)].iloc[0]
   lines.append(f'{sc} & {n} & {a.mae:.3f} & {100*a.sensitivity:.1f} & {100*a.fpr:.1f} & '+ ('---' if m=='chronos_missing' else f'{a.wins}/{a.paired_sites}')+' '+r'\\')
 lines +=[r'\bottomrule\end{tabular}\end{center}']
(P/'all_sites_supplement.tex').write_text('\n'.join(lines))
print('Rebuilt all-site comparisons and site-level figure from archived predictions summaries.')
