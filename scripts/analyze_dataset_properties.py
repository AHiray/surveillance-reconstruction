"""Descriptive EDA of the three frozen forecasting datasets, without interpolation."""
from pathlib import Path
import os,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
OUT=ROOT/'results/dataset_properties';OUT.mkdir(exist_ok=True)
NAMES={'cdc':'CDC: 30 selected streams','stanford':'San José: one daily plant','swiss':'Swiss: 14 SARS-N2 plants'}
COLORS={'cdc':'#366a9c','stanford':'#c87930','swiss':'#268374'}
DATA={k:pd.read_csv(ROOT/f'data/processed/{k}_observations.csv',parse_dates=['date']).sort_values(['stream_id','date']) for k in NAMES}
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before={k:digest(ROOT/f'data/processed/{k}_observations.csv') for k in DATA}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=170,bbox_inches='tight')
 plt.close(fig)
rows=[];pairs=[];summaries=[]
for dataset,df in DATA.items():
 assert not df.duplicated(['stream_id','date']).any()
 for period in ['all','train','validation','test']:
  part=df if period=='all' else df[df.split==period]
  for site,g in part.groupby('stream_id'):
   exact=g[g.label_exact.astype(bool)];gap=g.date.diff().dt.days.dropna();y=exact.y
   rows.append(dict(dataset=dataset,period=period,stream_id=site,state=g.state.iloc[0],n=len(g),exact=len(exact),censored=int(g.is_censored.sum()),first=str(g.date.min().date()),last=str(g.date.max().date()),median_gap=gap.median(),gap_p90=gap.quantile(.9),gaps_over14=int((gap>14).sum()),gap_count=len(gap),span_density=len(g)/((g.date.max()-g.date.min()).days+1),log_iqr=(y.quantile(.75)-y.quantile(.25)) if len(y)>=20 else np.nan,log_sd=y.std() if len(y)>=20 else np.nan,log_skew=y.skew() if len(y)>=20 else np.nan,median_log=y.median(),raw_p05=exact.concentration.quantile(.05),raw_p95=exact.concentration.quantile(.95)))
   s=exact.set_index('date').y; s.index=pd.DatetimeIndex(s.index)
   for lag in [1,7,14,28,56,112]:
    past=s.copy();past.index=past.index+pd.Timedelta(days=lag)
    joint=pd.concat([s.rename('now'),past.rename('past')],axis=1).dropna()
    pairs.append(dict(dataset=dataset,period=period,stream_id=site,lag_days=lag,n_pairs=len(joint),correlation=joint.now.corr(joint.past) if len(joint)>=20 and joint.now.std()>0 and joint.past.std()>0 else np.nan,median_abs_change=(joint.now-joint.past).abs().median()))
  summaries.append(dict(dataset=dataset,period=period,sites=part.stream_id.nunique(),reports=len(part),exact=int(part.label_exact.sum()),censored=int(part.is_censored.sum()),censored_fraction=part.is_censored.mean(),first=str(part.date.min().date()),last=str(part.date.max().date())))
site=pd.DataFrame(rows);lag=pd.DataFrame(pairs);summary=pd.DataFrame(summaries)
agg=site.groupby(['dataset','period']).agg(median_site_gap=('median_gap','median'),median_site_gap_p90=('gap_p90','median'),median_site_iqr=('log_iqr','median'),sites_with_iqr_support=('log_iqr','count'),median_site_skew=('log_skew','median'),gaps_over14=('gaps_over14','sum'),all_gaps=('gap_count','sum')).reset_index()
a=lag[lag.lag_days==7].groupby(['dataset','period']).agg(median_site_lag7_r=('correlation','median'),sites_with_lag7_support=('correlation','count'),lag7_pairs=('n_pairs','sum'),median_site_abs_change7=('median_abs_change','median')).reset_index()
summary=summary.merge(agg).merge(a);summary.to_csv(OUT/'summary.csv',index=False);site.to_csv(OUT/'site_statistics.csv',index=False);lag.to_csv(OUT/'calendar_lag_pairs.csv',index=False)
# Within-identical-site comparison prevents membership alone explaining shifts.
matched=[]
for dataset in DATA:
 for metric in ['log_iqr','median_gap']:
  p=site[site.dataset==dataset].pivot(index='stream_id',columns='period',values=metric).dropna(subset=['train','test'])
  matched.append(dict(dataset=dataset,metric=metric,sites=len(p),train_median=p.train.median(),test_median=p.test.median(),median_paired_change=(p.test-p.train).median()))
 p=lag[(lag.dataset==dataset)&(lag.lag_days==7)].pivot(index='stream_id',columns='period',values='correlation').dropna(subset=['train','test'])
 matched.append(dict(dataset=dataset,metric='lag7_correlation_min20pairs',sites=len(p),train_median=p.train.median(),test_median=p.test.median(),median_paired_change=(p.test-p.train).median()))
pd.DataFrame(matched).to_csv(OUT/'matched_train_test.csv',index=False)
# Shared-calendar association across sites, with no filling of absent weeks.
from itertools import combinations
cross=[]
for dataset,df in DATA.items():
 e=df[df.label_exact.astype(bool)].copy();e['week']=e.date.dt.to_period('W-SUN').dt.start_time
 w=e.groupby(['week','stream_id']).y.median().unstack()
 for a,b in combinations(w.columns,2):
  p=w[[a,b]].dropna()
  if len(p)>=30 and p[a].std()>0 and p[b].std()>0:
   cross.append(dict(dataset=dataset,site_a=a,site_b=b,shared_weeks=len(p),correlation=p[a].corr(p[b])))
pd.DataFrame(cross).to_csv(OUT/'cross_site_weekly_pairs.csv',index=False)
# CDF pooled intervals; distribution/lag panels show sites, not pooled levels.
fig,axs=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
for i,(dataset,df) in enumerate(DATA.items()):
 gaps=df.groupby('stream_id').date.diff().dt.days.dropna().sort_values().to_numpy()
 axs[0].step(gaps,np.arange(1,len(gaps)+1)/len(gaps),where='post',label=NAMES[dataset],color=COLORS[dataset])
 for shift,period,marker in [(-.12,'train','o'),(.12,'test','s')]:
  q=site[(site.dataset==dataset)&(site.period==period)]
  axs[1].scatter(np.full(len(q),i+shift),q.log_iqr,marker=marker,color=COLORS[dataset],alpha=.65,s=25)
  z=lag[(lag.dataset==dataset)&(lag.period==period)&(lag.lag_days==7)].correlation.dropna()
  axs[2].scatter(np.full(len(z),i+shift),z,marker=marker,color=COLORS[dataset],alpha=.65,s=25)
axs[0].set(xlim=(0,30),ylim=(0,1.02),xlabel='Days between retained reports',ylabel='Fraction of intervals',title='A. Actual sampling cadence');axs[0].legend(fontsize=7);axs[0].axvline(7,ls=':',c='grey')
for ax in axs[1:]:ax.set_xticks(range(3),['CDC','San José','Swiss']);ax.grid(axis='y',alpha=.2)
axs[1].set(ylabel='Within-site IQR (log10 target units)',title='B. Signal range changes');axs[2].set(ylabel='Correlation of exact 7-day pairs',ylim=(-1,1),title='C. Calendar-aligned persistence')
axs[1].plot([],[],marker='o',ls='',color='grey',label='Training');axs[1].plot([],[],marker='s',ls='',color='grey',label='Test');axs[1].legend(fontsize=8)
fig.suptitle('Three different measurement regimes\nEach dot is a site (circle: training, square: test); ≥20 exact reports/pairs required; no interpolation',fontsize=13)
save(fig,'comparison')
# Show all sites, centered only for retrospective visualization; missing months break lines.
fig,axs=plt.subplots(3,1,figsize=(12,8.2),layout='constrained')
for ax,(dataset,df) in zip(axs,DATA.items()):
 exact=df[df.label_exact.astype(bool)].copy();exact['month']=exact.date.dt.to_period('M').dt.to_timestamp()
 for sid,g in exact.groupby('stream_id'):
  med=g.groupby('month').y.median();med=med.reindex(pd.date_range(df.date.min().to_period('M').to_timestamp(),df.date.max().to_period('M').to_timestamp(),freq='MS'))
  ax.plot(med.index,med-g.y.median(),lw=.8 if dataset!='stanford' else 1.8,alpha=.45 if dataset!='stanford' else 1,color=COLORS[dataset])
 test=df.loc[df.split=='test','date'].min();ax.axvline(test,c='black',ls='--',lw=1);ax.axvspan(test,df.date.max(),color='grey',alpha=.08)
 ax.set(title=NAMES[dataset],ylabel='Centered log10 signal');ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'));ax.grid(axis='y',alpha=.2)
fig.suptitle('Monthly wastewater signal at every selected site\nExact reports only; each line centered by its own full-history median; shaded region = test period',fontsize=13)
save(fig,'trajectories')
# CDC monthly support separates an absent report from a censored result.
c=DATA['cdc'].copy();c['month']=c.date.dt.to_period('M').dt.to_timestamp();months=pd.date_range(c.month.min(),c.month.max(),freq='MS');order=c.groupby('stream_id').state.first().sort_values().index
counts=c.groupby(['stream_id','month']).size().unstack().reindex(index=order,columns=months).fillna(0)
cens=c.groupby(['stream_id','month']).is_censored.mean().unstack().reindex(index=order,columns=months)
fig,axs=plt.subplots(2,1,figsize=(13,11),layout='constrained')
for ax,values,title,cmap,vmax in [(axs[0],counts,'A. Number of reports (white = none)','Blues',counts.to_numpy().max()),(axs[1],cens,'B. Censored fraction (grey = no reports)','YlOrRd',1)]:
 cm=plt.get_cmap(cmap).copy();cm.set_bad('#dedede');im=ax.imshow(values,aspect='auto',cmap=cm,vmin=0,vmax=vmax,interpolation='none')
 ax.set_yticks(range(len(order)),[f"{c[c.stream_id==s].state.iloc[0].upper()} {s.split('_')[1]}" for s in order],fontsize=7);ticks=np.arange(0,len(months),6);ax.set_xticks(ticks,[months[i].strftime('%Y-%m') for i in ticks],rotation=30);ax.set_title(title);fig.colorbar(im,ax=ax,fraction=.02,pad=.01)
fig.suptitle('CDC observation process: fewer reports and non-detects are different problems',fontsize=14);save(fig,'cdc_observation_process')
# Dataset-specific information retained in processed subset.
sj=DATA['stanford'];raw=np.log10(sj.raw_concentration);norm=sj.y;pm=np.log10(sj.pmmov)
sw=DATA['swiss'];positive_rep=sw[(sw.n_replicates>=2)&(sw.concentration>0)].copy();positive_rep['cv']=positive_rep.replicate_sd/positive_rep.concentration
flow=[]
for sid,g in sw.groupby('stream_id'):
 valid=g[g.flow>0];flow.append(dict(stream_id=sid,flow_p90_p10=valid.flow.quantile(.9)/valid.flow.quantile(.1),flow_log_concentration_corr=np.log10(valid.flow).corr(valid.y),replicate_cv_median=(g.replicate_sd/g.concentration.where(g.concentration>0)).median()))
flow=pd.DataFrame(flow);flow.to_csv(OUT/'swiss_measurement_properties.csv',index=False)
extras=dict(san_jose=dict(raw_vs_normalized_log_correlation=raw.corr(norm),raw_log_sd=raw.std(),normalized_log_sd=norm.std(),pmmov_log_sd=pm.std(),median_abs_daily_change_raw=raw.diff().abs().median(),median_abs_daily_change_normalized=norm.diff().abs().median()),swiss=dict(reported_zero_days=int(sw.is_reported_zero.sum()),valid_flow_days=int(sw.flow_valid.sum()),repeated_positive_days=len(positive_rep),replicate_cv_median=positive_rep.cv.median(),replicate_cv_p90=positive_rep.cv.quantile(.9),median_site_flow_p90_p10=flow.flow_p90_p10.median(),sites=len(flow)))
(OUT/'measurement_properties.json').write_text(json.dumps(extras,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
axs[0].plot(sj.date,raw-raw.mean(),lw=.8,alpha=.75,label='Unnormalized N',color='#366a9c');axs[0].plot(sj.date,norm-norm.mean(),lw=.8,alpha=.75,label='N/PMMoV',color='#c87930');axs[0].set(title='San José: normalization changes the target',ylabel='Log10 signal minus its full-history mean');axs[0].legend();axs[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'));axs[0].tick_params(axis='x',rotation=30)
axs[1].scatter(np.log10(positive_rep.concentration),positive_rep.cv,s=4,alpha=.18,color='#268374');axs[1].set(title='Swiss: replicate disagreement varies',xlabel='Log10 mean concentration (copies/L)',ylabel='Replicate coefficient of variation',ylim=(0,positive_rep.cv.max()*1.05));axs[1].text(.02,.97,f'Positive means, ≥2 replicates: n={len(positive_rep):,}\nMedian CV={positive_rep.cv.median():.3f}',va='top',transform=axs[1].transAxes,fontsize=9)
fig.suptitle('Measurement information beyond the forecasting target\nDescriptive associations; normalization and replicate dispersion do not identify infection prevalence',fontsize=12);save(fig,'measurement_properties')
assert before=={k:digest(ROOT/f'data/processed/{k}_observations.csv') for k in DATA}
(OUT/'manifest.json').write_text(json.dumps(dict(source_sha256=before,script_sha256=digest(Path(__file__)),frozen_inputs_unchanged=True,note='Exploratory description of three original processed datasets; Oregon separate, no new forecast fitting.',files={p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}),indent=2)+'\n')
print(summary.to_string(index=False));print(json.dumps(extras,indent=2))
