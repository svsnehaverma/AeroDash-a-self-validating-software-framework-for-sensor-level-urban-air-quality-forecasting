"""Normalize archive CSV and raw API observations into hour-ending UTC values."""
import re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from download_data import key,slug

def choose(cols,aliases,required=True):
    d={key(str(c)):c for c in cols}
    for a in aliases:
        if key(a) in d:return d[key(a)]
    if required:raise ValueError(f'Cannot identify {aliases[0]} in columns {list(cols)}')

def timestamp(s):
    numeric=pd.to_numeric(s,errors='coerce')
    if numeric.notna().mean()>.99:
        med=numeric.abs().median(); unit='ns' if med>1e17 else 'us' if med>1e14 else 'ms' if med>1e11 else 's'
        return pd.to_datetime(numeric,unit=unit,utc=True,errors='coerce')
    return pd.to_datetime(s,utc=True,errors='coerce',format='mixed')

def parse_frame(df,variable,raw=False,stamp_mode='start'):
    cols=df.columns
    sensor=choose(cols,['Sensor Name','Sensor','Sensor ID','Sensor Identifier','Platform Name','Device Name','Name'])
    # Prefer explicit interval boundaries over ambiguous timestamp labels.
    start_col=choose(cols,['Start Datetime','Interval Start','Period Start','Start Time'],False) if not raw else None
    end_col=choose(cols,['End Datetime','Interval End','Period End','End Time'],False) if not raw else None
    ts=start_col or end_col or choose(cols,['Timestamp','Time','DateTime','Date Time','Date','Time Bucket','Bucket','Time Stamp','Start Datetime','End Datetime'])
    effective_stamp_mode='start' if start_col is not None else 'end' if end_col is not None else stamp_mode
    val=choose(cols,['Mean','Value Mean','Mean Value','Average','Avg','Average Value','Value Avg','Value Average','Arithmetic Mean','Mean Concentration','Value','Reading'])
    vc=choose(cols,['Variable','Data Variable','Variable Name'],False); flag=choose(cols,['Flagged as Suspect Reading','Flagged','Flag','Suspect','Suspect Reading','Is Suspect','Is Flagged','Quality Flag'],False)
    unit=choose(cols,['Unit','Units','Measurement Unit'],False)
    if vc is not None: df=df[df[vc].astype(str).map(key)==key(variable)]
    t=timestamp(df[ts]); y=pd.to_numeric(df[val],errors='coerce')
    flags=pd.Series(False,index=df.index)
    if flag is not None:
        f=df[flag].astype(str).str.strip().str.lower(); known={'true','false','1','0','1.0','0.0','yes','no','nan','','none','<na>','suspect','valid','invalid','good','bad'}
        if not set(f.unique()).issubset(known): raise ValueError(f'Unrecognised quality flag values: {f.unique()[:15]}')
        flags=f.isin(['true','1','1.0','yes','suspect','invalid','bad'])
    audit=dict(rows=len(df),negative=int((y<0).sum()),zero=int((y==0).sum()),flagged=int(flags.sum()),flag_column=str(flag or ''),value_column=str(val),timestamp_column=str(ts),bad_timestamp=int(t.isna().sum()),unit=';'.join(sorted(set(df[unit].dropna().astype(str)))) if unit is not None else 'unreported')
    if len(df) and t.isna().mean()>.05:raise ValueError('More than 5% of timestamps cannot be parsed; inspect the source schema')
    good=t.notna()&y.notna()&np.isfinite(y)&(y>=0)&~flags&df[sensor].notna()
    t=t[good]
    # Canonical quarter-hour start labels. End-labelled archives may be specified explicitly.
    if not raw and effective_stamp_mode=='end': t=t-pd.Timedelta(minutes=15)
    z=pd.DataFrame({'sensor':df.loc[good,sensor].astype(str).str.strip(),'quarter':t.dt.floor('15min'),'value':y[good]})
    return z,audit

def read_source(path,variable,raw=False,stamp_mode='start'):
    p=Path(path); frames=[]; audits=[]
    def read(f):
        for df in pd.read_csv(f,chunksize=250000,low_memory=False):
            q,a=parse_frame(df,variable,raw,stamp_mode);frames.append(q);audits.append(a)
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.lower().endswith('.csv') and not n.startswith('__MACOSX'):
                    with z.open(n) as f:read(f)
    else:read(p)
    if not frames:raise ValueError('No CSV data')
    x=pd.concat(frames,ignore_index=True)
    # Duplicated quarter means in an aggregate source are averaged and audited.
    q=x.groupby(['sensor','quarter'],as_index=False).value.mean()
    a={k:sum(z[k] for z in audits) for k in ['rows','negative','zero','flagged','bad_timestamp']}
    a.update({k:';'.join(sorted(set(str(z[k]) for z in audits))) for k in ['flag_column','value_column','timestamp_column','unit']})
    a['duplicate_or_raw_within_quarter']=len(x)-len(q)
    return q,a

def canonical_unit(s):
    x=s.lower().replace('µ','u').replace('μ','u').replace('³','3').replace('−','-').replace('⁻','-').replace(' ','').replace('^','')
    if x in ('ug/m3','ugm-3','ug/m-3','ugm3'):return 'ug/m3'
    if x in ('mg/m3','mgm-3','mgm3'):return 'mg/m3'
    return x

def prepare(manifest,variable,cutoff,stamp_mode='start',min_quarters=3):
    frames=[];audits=[]; units=set()
    for r in manifest[manifest.variable==variable].itertuples():
        if not r.sha256:continue
        raw='recent_raw' in r.path
        q,a=read_source(r.path,variable,raw,stamp_mode)
        start=pd.Timestamp(r.month+'-01',tz='UTC');end=start+pd.offsets.MonthBegin(1)
        q=q[(q.quarter>=start)&(q.quarter<end)&(q.quarter+pd.Timedelta(minutes=15)<=cutoff)]
        a.update(variable=variable,month=r.month,path=r.path,usable_quarters=len(q),raw_api=raw)
        if a['unit']!='unreported' and a['unit']:units.update(canonical_unit(u) for u in a['unit'].split(';') if u and u!='unreported')
        frames.append(q);audits.append(a)
    if len(units)>1: raise ValueError(f'{variable}: inconsistent reported units {units}; harmonise before modelling')
    if not frames:raise ValueError(f'No usable sources for {variable}')
    q=pd.concat(frames,ignore_index=True).groupby(['sensor','quarter'],as_index=False).value.mean()
    q['time']=q.quarter.dt.floor('h')+pd.Timedelta(hours=1)
    h=q.groupby(['sensor','time']).value.agg(['mean','count']).reset_index(); h=h[(h['count']>=min_quarters)&(h.time<=cutoff)]
    h=h.rename(columns={'mean':'value','count':'quarters'});h['variable']=variable
    return h,pd.DataFrame(audits),next(iter(units),'unreported')
