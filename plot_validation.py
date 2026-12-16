import pandas as pd
import numpy as np

def figures(out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    def save(fig,n):
        fig.tight_layout();fig.savefig(out/(n+'.pdf'));fig.savefig(out/(n+'.png'),dpi=220);plt.close(fig)
    b=pd.read_csv(out/'coverage_matched.csv');b=b[b.comparison=='exact_retrospective'];vs=b.variable.unique()
    for h in (60,120,180):
        fig,axs=plt.subplots((len(vs)+2)//3,3,figsize=(13,3.7*((len(vs)+2)//3)),squeeze=False)
        for ax,v in zip(axs.flat,vs):
            for m,g in b[(b.variable==v)&(b.lead_minutes==h)].groupby('method'):ax.plot(100*g.publication_coverage,g.pooled_WAPE,marker='o',label=m)
            ax.set(title=v,xlabel='Common eligible publication (%)',ylabel='Pooled WAPE (%)');ax.grid(alpha=.2);ax.legend(fontsize=7)
        for ax in list(axs.flat)[len(vs):]:ax.set_visible(False)
        save(fig,f'Fig_equal_coverage_{h//60}h')
    iv=pd.read_csv(out/'adaptive_interval_summary.csv');fig,ax=plt.subplots(figsize=(11,4.5));z=iv[iv.lead_minutes==120].pivot(index='variable',columns='method',values='interval_coverage');(z*100).plot.bar(ax=ax);ax.axhline(90,ls='--',color='black');ax.set(ylabel='Empirical coverage (%)',xlabel='Pollutant',ylim=(0,105));ax.legend(fontsize=8);save(fig,'Fig_adaptive_interval_coverage')
    r=pd.read_csv(out/'retraining_summary.csv');r=r[(r.scenario=='clean')&(r.phase=='all')];z=r.pivot(index=['variable','lead_minutes'],columns='model',values='sensor_mean_MAE');z['skill']=100*(1-z.refitted_runtime_Ridge/z.frozen_runtime_Ridge);fig,ax=plt.subplots(figsize=(10,4));z.skill.unstack().plot.bar(ax=ax);ax.axhline(0,color='black',lw=.7);ax.set_ylabel('Refitted vs frozen Ridge MAE reduction (%)');save(fig,'Fig_retraining_skill')
    if (out/'repeated_fault_summary.csv').exists():
        f=pd.read_csv(out/'repeated_fault_summary.csv');f=f[f.phase=='event'];fig,ax=plt.subplots(figsize=(11,4));p=f.groupby(['scenario','policy']).publication_coverage.mean().unstack();(100*p).plot.bar(ax=ax);ax.set_ylabel('Mean event publication (%)');ax.legend(fontsize=7);save(fig,'Fig_repeated_faults')
    if (out/'latency_summary.csv').exists():
        l=pd.read_csv(out/'latency_summary.csv');fig,ax=plt.subplots(figsize=(6,4));ax.plot(l.streams,l.median_ms,marker='o',label='Median');ax.plot(l.streams,l.p95_ms,marker='s',label='P95');ax.set(xlabel='Local prototype streams',ylabel='HTTP + inference + database roundtrip (ms)');ax.legend();save(fig,'Fig_local_latency')
