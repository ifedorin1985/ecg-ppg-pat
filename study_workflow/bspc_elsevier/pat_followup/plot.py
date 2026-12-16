"""Draw the matched-cohort comparisons and the pooled risk–coverage curve."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
table=pd.read_csv(ROOT/'cohort_results.csv')
risk=pd.read_csv(ROOT/'risk_coverage.csv')
plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(8.7,3.5),layout='constrained')
ax=axes[0]
sites=['External','Barcelona','MIMIC','Queensland','EPIC','SIS']
x=np.arange(len(sites))
for i,(method,label,color,marker) in enumerate([
        ('live PAT','Signal-onset PAT','#125778','o'),
        ('ppg_full on live PAT support','PPG only','#63534d','s')]):
    rows=table[table.method.eq(method)].set_index('scope').loc[sites]
    ax.errorbar(rows.accuracy,x+(i-.5)*.24,xerr=np.vstack((rows.accuracy-rows.lo,rows.hi-rows.accuracy)),
                color=color,marker=marker,markersize=4.2,linewidth=1.05,capsize=2,label=label,linestyle='none')
ax.set_yticks(x,sites)
ax.invert_yaxis()
ax.axvline(50,color='.55',linestyle=':',linewidth=.8)
ax.set(xlabel='Accuracy on the same pairs (%)',xlim=(15,99))
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2)
ax=axes[1]
for method,label,color,style in [
        ('absolute change','Absolute change','#125778','-'),
        ('spread score','Change / variability','#63534d','--')]:
    rows=risk[(risk.scope=='External')&(risk.method==method)&(risk.coverage>=30)]
    ax.plot(rows.coverage,100-rows.accuracy,color=color,linestyle=style,linewidth=1.3,label=label)
for method,label,marker in [('record PAT','Record-start PAT','o'),('live PAT','Signal-onset PAT','s')]:
    r=table[(table.scope=='External')&(table.method==method)].iloc[0]
    ax.plot(r.coverage,100-r.accuracy,marker=marker,markersize=4.4,color='.2',linestyle='none',label=label)
ax.axvline(100*1931/3001,color='.65',linestyle=':',linewidth=.8)
ax.set(xlabel='Coverage (%)',ylabel='Error among answers (%)',xlim=(29,82))
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2)
for idx,ax in enumerate(axes):
    ax.text(-.095,1.03,f'({chr(97+idx)})',transform=ax.transAxes,fontsize=9)
for ext in ('pdf','png'):
    fig.savefig(ROOT/f'pat_followup.{ext}',dpi=220,bbox_inches='tight')
