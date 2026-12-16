"""Reproduce exact-lead publication figures without retraining. Input: completed result directory or ZIP."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

LEADS=[60,120,180]
ORDER=['CO','NO2','O3','PM1','PM2.5','PM10','PM 4','NO','NOx']
LABEL={'NO2':'NO₂','O3':'O₃','PM1':'PM₁','PM2.5':'PM₂.₅','PM10':'PM₁₀','PM 4':'PM₄','NOx':'NOₓ'}
MODEL='Validation_ensemble'
def label(v): return LABEL.get(v,v)
class Source:
    def __init__(self,path):
        self.path=Path(path)
        self.z=zipfile.ZipFile(path) if self.path.is_file() else None
        self.root=''
        if self.z:
            hits=[n for n in self.z.namelist() if n.endswith('/matched_summary.csv') or n=='matched_summary.csv']
            if len(hits)!=1: raise ValueError('Expected exactly one matched_summary.csv in archive')
            self.root=hits[0][:-len('matched_summary.csv')]
    def open(self,name):
        return self.z.open(self.root+name) if self.z else (self.path/name).open('rb')
    def table(self,name,**kwargs):
        with self.open(name) as f:return pd.read_csv(f,**kwargs)
    def json(self,name):
        with self.open(name) as f:return json.load(f)
    def close(self):
        if self.z:self.z.close()

def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(out/(name+'.png'),dpi=240,bbox_inches='tight')
    plt.close(fig)

def generate(source,out,start='2026-11-01',days=7,all_sensors=False):
    src=Source(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with src.open('SUCCESS.txt') as f:
        if 'completed' not in f.read().decode().lower():raise ValueError('Training not marked complete')
    meta=src.json('run_metadata.json')
    units=src.json('units.json')
    summary=src.table('matched_summary.csv')
    if meta.get('smoke_not_scientific'): print('WARNING: smoke run; not for scientific interpretation',flush=True)
    test=summary[(summary.split=='test')&summary.lead_minutes.isin(LEADS)].copy()
    if test.empty or test.duplicated(['variable','lead_minutes','model']).any():raise ValueError('Missing or duplicate test summaries')
    ens=test[test.model==MODEL].copy()
    order=[v for v in ORDER if v in set(ens.variable)]
    if len(ens)!=len(order)*3 or set(ens.lead_minutes)!=set(LEADS):raise ValueError('Missing ensemble lead')
    ens.to_csv(out/'ensemble_1_2_3h.csv',index=False)
    test.to_csv(out/'all_models_1_2_3h.csv',index=False)
    ss=src.table('sensor_summary.csv')
    sel=ss[(ss.split=='selection')&(ss.model==MODEL)&ss.lead_minutes.isin(LEADS)]
    # Selection-period completeness, not November accuracy; one sensor per pollutant.
    ranked=sel.groupby(['variable','sensor']).agg(leads=('lead_minutes','nunique'),n=('n','min')).reset_index()
    chosen=ranked[ranked.leads==3].sort_values(['variable','n','sensor'],ascending=[True,False,True]).drop_duplicates('variable')
    if set(order)-set(chosen.variable):raise ValueError('Missing validation-selected display sensor')
    chosen.to_csv(out/'display_sensor_selection.csv',index=False)
    start=pd.Timestamp(start,tz='UTC');end=start+pd.Timedelta(days=days)
    idx=pd.date_range(start,end,freq='15min',inclusive='left')
    fields=['sensor','split','origin','target','lead_minutes','actual','Persistence',MODEL,'PI90_lower','PI90_upper']
    data={}
    for v in order:
        sensor=chosen.set_index('variable').loc[v,'sensor']
        filename='predictions_'+v.replace(' ','_')+'.csv.gz'
        parts=[]
        with src.open(filename) as f:
            for chunk in pd.read_csv(f,compression='gzip',usecols=fields,chunksize=150000):
                sub=chunk[(chunk.split=='test')&chunk.lead_minutes.isin(LEADS)]
                if not all_sensors:sub=sub[sub.sensor==sensor]
                # UTC comparison only after filtering.
                ts=pd.to_datetime(sub.target,utc=True)
                sub=sub.loc[(ts>=start)&(ts<end)].copy()
                if len(sub):parts.append(sub)
        d=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=fields)
        d['target']=pd.to_datetime(d.target,utc=True)
        d['origin']=pd.to_datetime(d.origin,utc=True)
        if d.duplicated(['sensor','target','lead_minutes']).any():raise ValueError('Duplicate forecast keys: '+v)
        if not ((d.target-d.origin).dt.total_seconds()/60==d.lead_minutes).all():raise ValueError('Incorrect exact lead: '+v)
        d.insert(0,'variable',v)
        data[v]=d
        print(v,'display sensor',sensor,'rows',len(d),flush=True)
    selected={v:chosen.set_index('variable').loc[v,'sensor'] for v in order}
    shown=pd.concat([data[v][data[v].sensor==selected[v]] for v in order],ignore_index=True)
    shown.to_csv(out/'plotted_values.csv.gz',index=False,compression='gzip')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9})
    def plot(ax,d,v,h,sensor,short=True):
        q=d[(d.sensor==sensor)&(d.lead_minutes==h)].set_index('target').reindex(idx)
        ax.plot(idx,q.actual,label='Observed',color='#202020',lw=.9)
        ax.plot(idx,q[MODEL],label='Ensemble',color='#0072B2',lw=.9,alpha=.9)
        # Missing observations remain blank; no interpolation.
        unit=units.get(v,'unknown')
        unit='µg/m³' if unit=='ug/m3' else unit
        ax.set_ylabel(unit)
        ax.set_xlim(start,end)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1,days//4)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.grid(axis='y',alpha=.18)
        ax.set_title(f'{label(v)} — {h//60} h' if not short else label(v),loc='left',fontweight='bold')
        if not q.actual.notna().any():ax.text(.5,.5,'No matched observations',ha='center',transform=ax.transAxes)
        return q
    for h in LEADS:
        fig,axs=plt.subplots((len(order)+2)//3,3,figsize=(12,8.2),squeeze=False,sharex=True,layout='constrained')
        for ax,v in zip(axs.flat,order):
            plot(ax,data[v],v,h,selected[v])
            ax.text(.02,.98,selected[v].replace('PER_',''),ha='left',va='top',transform=ax.transAxes,fontsize=6.5,bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
        for ax in list(axs.flat)[len(order):]:ax.set_visible(False)
        handles,labels=axs.flat[0].get_legend_handles_labels()
        axs.flat[0].legend(handles,labels,loc='upper right',fontsize=7,frameon=False)
        fig.suptitle(f'{h//60}-hour-ahead observed and predicted concentrations\n{start:%d %b}–{(end-pd.Timedelta(days=1)):%d %b %Y} | UTC | validation-selected display sensors',fontsize=12)
        save(fig,out,f'Fig_concentrations_{h//60}h')
    # Per pollutant, 3 leads, same scale and sensor, optional all matched display-window sensors.
    subdir=out/'per_pollutant';subdir.mkdir(exist_ok=True)
    for v in order:
        sensors=sorted(set(data[v].sensor)) if all_sensors else [selected[v]]
        for sensor in sensors:
            fig,axs=plt.subplots(3,1,figsize=(10,6.8),sharex=True,sharey=True,layout='constrained')
            for ax,h in zip(axs,LEADS):plot(ax,data[v],v,h,sensor,short=False)
            axs[-1].set_xlabel('Target time (UTC)')
            handles,labels=axs[0].get_legend_handles_labels()
            axs.flat[0].legend(handles,labels,loc='upper right',fontsize=7,frameon=False)
            fig.suptitle(sensor,fontsize=11)
            save(fig,subdir,v.replace(' ','_')+('_'+sensor if all_sensors else '')+'_1_2_3h')
    # Two separate summary figures: relative improvement and absolute WAPE.
    for metric,title,name,fmt in [('skill_pct','MAE reduction relative to persistence (%)','Fig_skill_1_2_3h','.1f'),('WAPE','Sensor-averaged WAPE (%)','Fig_WAPE_1_2_3h','.1f')]:
        fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
        x=np.arange(len(order));width=.25
        for i,h in enumerate(LEADS):
            vals=ens[ens.lead_minutes==h].set_index('variable').reindex(order)[metric]
            ax.bar(x+(i-1)*width,vals,width,label=f'{h//60} h')
        ax.set_xticks(x,[label(v) for v in order]);ax.set_ylabel(title);ax.legend(frameon=False,ncol=3);ax.grid(axis='y',alpha=.2);ax.axhline(0,color='black',lw=.6)
        save(fig,out,name)
    # Direct model comparison on dimensionless skill; all pollutants retained.
    key=['Validation_ensemble','Validation_selected','Global_multivariate','Global_weather','TCN','CNN_LSTM','Persistence']
    a=test[test.model.isin(key)].groupby(['model','lead_minutes']).skill_pct.mean().unstack()
    a=a.reindex([k for k in key if k in a.index]);a.to_csv(out/'mean_model_skill.csv')
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    y=np.arange(len(a));w=.23
    for i,h in enumerate(LEADS):ax.barh(y+(i-1)*w,a[h],w,label=f'{h//60} h')
    ax.set_yticks(y,[i.replace('_',' ') for i in a.index]);ax.invert_yaxis();ax.axvline(0,color='black',lw=.7);ax.set_xlabel('Mean MAE reduction vs persistence (%)');ax.legend(frameon=False,ncol=3);ax.grid(axis='x',alpha=.2)
    save(fig,out,'Fig_model_comparison')
    src.close()
    (out/'README.txt').write_text(
        'Exact 60, 120, 180 minute forecasts of quarter-ending mean concentrations, not hourly averages.\n'
        'Model: Validation_ensemble, selected using October data. Display sensors: highest minimum matched selection-period count across the three leads; alphabetical ties. Same sensor for each lead. Fixed UTC window, not selected by test error. Missing values remain gaps.\n'
        'Summary metrics use all matched test data, not just the display week. WAPE is sensor-averaged, pooled_WAPE is also in CSV. November is exploratory. Figures do not imply regulatory-grade accuracy.\n')
    print('Figures complete:',out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--out-dir',type=Path,default=None)
    p.add_argument('--start',default='2026-11-01')
    p.add_argument('--days',type=int,default=7)
    p.add_argument('--all-sensors',action='store_true')
    a=p.parse_args()
    if a.days<1:p.error('days must be positive')
    out=a.out_dir or (a.results/'paper_figures' if a.results.is_dir() else a.results.with_suffix('').with_name(a.results.stem+'_paper_figures'))
    generate(a.results,out,a.start,a.days,a.all_sensors)
if __name__=='__main__':main()
