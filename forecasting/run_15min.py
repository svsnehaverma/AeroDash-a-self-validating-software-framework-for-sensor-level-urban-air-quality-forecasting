#!/usr/bin/env python3
"""Quarter-hour, exact-lead, quality-aware multi-pollutant forecasting."""
import argparse, hashlib, json, tempfile, warnings, zipfile, gc
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from download_data import download, slug, sha, key
from prepare_data import parse_frame, choose, timestamp, canonical_unit

VARS=['PM1','PM2.5','PM10','CO','PM 4','NO','NOx','NO2','O3']
WEATHER=['Temperature','Humidity','Relative Humidity','Wind Speed','Wind Direction','Rainfall','Atmospheric Pressure','Solar Radiation']
LEADS=np.array([1,2,4,8,12]); SEED=42
START=pd.Timestamp('2025-01-01',tz='UTC'); OCT=pd.Timestamp('2026-10-01',tz='UTC'); SELECT=pd.Timestamp('2026-10-16',tz='UTC'); CAL=pd.Timestamp('2026-10-24',tz='UTC'); TEST=pd.Timestamp('2026-11-01',tz='UTC'); END=pd.Timestamp('2026-12-01',tz='UTC')
SPLITS={'train':(START,OCT),'tune':(OCT,SELECT),'selection':(SELECT,CAL),'calibration':(CAL,TEST),'test':(TEST,END)}
MONTHS=[(2025,m) for m in range(1,13)]+[(2026,m) for m in range(1,12)]
GRID=pd.date_range(START,END,freq='15min'); T=len(GRID)

def archive_path(root,v,month):
    base=root/slug(v)/month
    return next((p for p in [base.with_suffix('.csv'),base.with_suffix('.zip')] if p.is_file()),None)

@contextmanager
def members(path):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX')]
            if not names:raise ValueError(f'No CSV in {path}')
            def it():
                for n in names:
                    with z.open(n) as f:yield f
            yield it()
    else:
        with path.open('rb') as f:yield iter([f])

def read_quarters(path,v,month,weather=False):
    frames=[]; audits=[]; locations=[]
    start=pd.Timestamp(month+'-01',tz='UTC'); end=start+pd.offsets.MonthBegin(1)
    with members(path) as files:
        for f in files:
            for d in pd.read_csv(f,chunksize=200000,low_memory=False):
                if not weather:
                    q,a=parse_frame(d,v,False,'start')
                    # Coordinates taken from training-month records only. Never from validation/test.
                    if start<OCT:
                        sn=choose(d.columns,['Sensor Name','Sensor','Sensor ID'],False); lat=choose(d.columns,['Sensor Centroid Latitude','Latitude','Sensor Latitude'],False); lon=choose(d.columns,['Sensor Centroid Longitude','Longitude','Sensor Longitude'],False)
                        if sn and lat and lon:
                            loc=d[[sn,lat,lon]].copy();loc.columns=['sensor','lat','lon'];loc.sensor=loc.sensor.astype(str).str.strip();loc.lat=pd.to_numeric(loc.lat,errors='coerce');loc.lon=pd.to_numeric(loc.lon,errors='coerce');loc=loc[loc.lat.between(-90,90)&loc.lon.between(-180,180)]
                            if len(loc):locations.append(loc.groupby('sensor').agg(lat=('lat','median'),lon=('lon','median')).reset_index())
                else:
                    # Weather differs from pollution: retain negative temperatures and wind directions.
                    sn=choose(d.columns,['Sensor Name','Sensor','Sensor ID']); st=choose(d.columns,['Start Datetime','Interval Start','Period Start','Start Time'],False); en=choose(d.columns,['End Datetime','Interval End','Period End','End Time'],False); tc=st or en
                    if not tc:raise ValueError('Weather archive needs explicit interval boundaries')
                    vc=choose(d.columns,['Mean Value','Mean','Value','Average']); var=choose(d.columns,['Variable','Variable Name'],False); unit=choose(d.columns,['Units','Unit'],False); flag=choose(d.columns,['Flagged as Suspect Reading','Flagged','Flag','Suspect','Quality Flag'],False)
                    if var:d=d[d[var].astype(str).map(key)==key(v)]
                    t=timestamp(d[tc]); t=t if st else t-pd.Timedelta(minutes=15); y=pd.to_numeric(d[vc],errors='coerce'); suspect=pd.Series(False,index=d.index)
                    if flag:
                        fl=d[flag].astype(str).str.strip().str.lower(); suspect=~fl.isin(['false','0','0.0','no','nan','','none','<na>','valid','good'])
                    ok=t.notna()&np.isfinite(y)&~suspect&d[sn].notna();q=pd.DataFrame({'sensor':d.loc[ok,sn].astype(str).str.strip(),'quarter':t[ok].dt.floor('15min'),'value':y[ok]});a={'rows':len(d),'negative':int((y<0).sum()),'flagged':int(suspect.sum()),'bad_timestamp':int(t.isna().sum()),'unit':';'.join(sorted(d[unit].dropna().astype(str).unique())) if unit else 'unreported'}
                frames.append(q[(q.quarter>=start)&(q.quarter<end)]);audits.append(a)
    if not frames:raise ValueError(f'No records: {path}')
    q=pd.concat(frames,ignore_index=True);n=len(q);q=q.groupby(['sensor','quarter'],as_index=False).value.mean();q['time']=q.pop('quarter')+pd.Timedelta(minutes=15)
    units={canonical_unit(u) for a in audits for u in str(a.get('unit','')).split(';') if u and u!='unreported'}
    audit=dict(variable=v,month=month,path=str(path),rows=sum(a['rows'] for a in audits),usable=len(q),negative=sum(a.get('negative',0) for a in audits),flagged=sum(a.get('flagged',0) for a in audits),bad_timestamp=sum(a.get('bad_timestamp',0) for a in audits),duplicate_rows=n-len(q),units=';'.join(sorted(units)))
    return q,audit,locations,units

def load_archives(a,out):
    required=[];missing=[];weather_paths=[]
    for v in a.variables:
        for y,m in MONTHS:
            month=f'{y}-{m:02d}';p=archive_path(a.data_dir,v,month)
            (required if p else missing).append((v,month,p))
    pd.DataFrame([dict(variable=v,month=m,path=str(p or ''),status='present' if p else 'missing') for v,m,p in required+missing]).to_csv(out/'archive_manifest.csv',index=False)
    if missing:raise SystemExit(f'{len(missing)} required pollutant archives missing. See {out}/archive_manifest.csv. No partial evaluation.')
    if a.fetch_weather:
        d=download(a.data_dir,a.weather_vars,MONTHS,END,include_december=False);d.to_csv(out/'weather_download_manifest.csv',index=False)
    weather_inventory=[]
    for v in a.weather_vars:
        for y,m in MONTHS:
            month=f'{y}-{m:02d}';p=archive_path(a.data_dir,v,month)
            weather_inventory.append(dict(variable=v,month=month,path=str(p or ''),status='present' if p else 'missing_optional'))
            if p:weather_paths.append((v,month,p))
    pd.DataFrame(weather_inventory).to_csv(out/'weather_archive_inventory.csv',index=False)
    panels={};weather={};audits=[];locations=[];units={}
    for v in a.variables+list(dict.fromkeys(v for v,_,_ in weather_paths)):
        is_weather=v not in a.variables;paths=weather_paths if is_weather else required;frames=[];vu=set(); print('Reading',v,flush=True)
        for _,m,p in [r for r in paths if r[0]==v]:
            q,ad,loc,u=read_quarters(p,v,m,is_weather);ad['sha256']=sha(p);audits.append(ad);locations.extend(loc);frames.append(q);vu.update(u)
        if len(vu)>1:raise ValueError(f'{v}: mixed units {vu}; harmonise first')
        if is_weather and 'direction' in v.lower() and vu and not all('deg' in u or u in ['°','degree','degrees','bearing'] for u in vu):raise ValueError(f'{v}: expected angular degrees, found {vu}')
        x=pd.concat(frames,ignore_index=True);del frames
        x=x.groupby(['time','sensor']).value.mean().unstack().reindex(GRID).astype('float32');units[v]=next(iter(vu),'unreported')
        if is_weather:weather[v]=x
        else:panels[v]=x
        pd.DataFrame(audits).to_csv(out/'data_audit.csv',index=False)
    if locations:
        loc=pd.concat(locations,ignore_index=True); spread=loc.groupby('sensor')[['lat','lon']].agg(lambda x:x.max()-x.min()); loc=loc.groupby('sensor')[['lat','lon']].median();loc['stable']=spread.max(axis=1)<=.005
    else:loc=pd.DataFrame(columns=['lat','lon','stable'])
    loc.to_csv(out/'training_sensor_coordinates.csv');(out/'units.json').write_text(json.dumps(units,indent=2))
    if not weather and not a.weather_csv:print('WARNING: no meteorological observations loaded; this run is pollution-only.',flush=True)
    return panels,weather,loc

def asof_weather(path):
    if not path:return None
    d=pd.read_csv(path); t=pd.to_datetime(d.pop('available_at'),utc=True,errors='raise');d=d.apply(pd.to_numeric,errors='raise');d.index=t.dt.ceil('15min');return d.groupby(level=0).last().reindex(GRID).ffill(limit=8)

def rolling(s,w,op,minp=None):return getattr(s.rolling(w,min_periods=minp or max(2,w//4)),op)()

def make_arrays(panels,weather,coords,a,out):
    roster=sorted(set().union(*[set(p.columns[p.loc[GRID<OCT].notna().sum()>=672]) for p in panels.values()]))
    if a.smoke:roster=[s for s in roster if any(s in p and p.loc[(GRID>=OCT)&(GRID<TEST),s].notna().sum()>=96 for p in panels.values())][:2]
    if not roster:raise ValueError('No training-defined sensors')
    V=len(a.variables);S=len(roster); y=np.stack([panels[v].reindex(columns=roster).to_numpy().T for v in a.variables],axis=-1).astype('float32');last=np.full_like(y,np.nan);scale=np.full_like(y,np.nan);eligible=np.zeros(y.shape,bool);quality=np.full(y.shape,np.nan,np.float32);mase=np.full_like(y,np.nan);peerlist={}; rows=[]
    for i,s in enumerate(roster):
        nearest=[]
        if s in coords.index and bool(coords.loc[s,'stable']):
            for j,t in enumerate(roster):
                if j==i or t not in coords.index or not bool(coords.loc[t,'stable']):continue
                la,lo=coords.loc[s,['lat','lon']].astype(float);lb,lob=coords.loc[t,['lat','lon']].astype(float);dist=111.2*np.hypot(la-lb,(lo-lob)*np.cos(np.deg2rad((la+lb)/2)))
                nearest.append((float(dist),j))
        nearest=sorted(nearest);peerlist[i]=nearest;rows.extend(dict(sensor=s,neighbour=roster[j],distance_km=d,rank=k+1) for k,(d,j) in enumerate(nearest[:3]))
    pd.DataFrame(rows,columns=['sensor','neighbour','distance_km','rank']).to_csv(out/'neighbours.csv',index=False)
    external=asof_weather(a.weather_csv); names=[]; X=None; roster_rows=[]
    for i,s in enumerate(roster):
        fs={}; idx=GRID; hour=idx.hour+idx.minute/60; fs.update(sin_hour=np.sin(hour*np.pi/12),cos_hour=np.cos(hour*np.pi/12),sin_day=np.sin(idx.dayofweek*2*np.pi/7),cos_day=np.cos(idx.dayofweek*2*np.pi/7))
        for k,v in enumerate(a.variables):
            tag=slug(v);raw=pd.Series(y[i,:,k]);obs=raw.shift(a.delay_quarters);valid=obs.notna();recent=obs.ffill(limit=4);hist=rolling(obs,672,'median',96);sc=pd.concat([hist,rolling(obs,96,'mean',24)*.25,pd.Series(.001,index=raw.index)],axis=1).max(axis=1);sc=sc.clip(lower=.001);ntrain=int(raw[GRID<OCT].notna().sum());active=ntrain>=672
            last[i,:,k]=recent;scale[i,:,k]=sc;eligible[i,:,k]=active & recent.notna() & (valid.rolling(96,min_periods=96).sum()>=48)&(valid.rolling(672,min_periods=672).sum()>=336)
            mase[i,:,k]=rolling((obs-obs.shift(96)).abs(),672,'mean',96); quality[i,:,k]=recent/(hist.clip(lower=.001));roster_rows.append(dict(sensor=s,variable=v,training_quarters=ntrain,eligible_roster=active))
            fs[tag+'_last']=recent/sc;fs[tag+'_logscale']=np.log1p(sc);fs[tag+'_coverage']=valid.rolling(96,min_periods=1).mean();fs[tag+'_drift']=np.log1p(rolling(obs,96,'median',24)/hist.clip(lower=.001));fs[tag+'_spike']=np.log1p(quality[i,:,k]);fs[tag+'_delta']=obs.diff()/sc
            for lag in [1,4,12,96]:fs[f'{tag}_lag{lag}']=obs.shift(lag)/sc
            for w in [4,12,24,96]:fs[f'{tag}_mean{w}']=rolling(obs,w,'mean')/sc
            if not a.no_spatial:
                # nearest three TRAINING-located sensors which measure this pollutant; leave self out.
                near=[j for _,j in peerlist[i] if np.isfinite(y[j,GRID<OCT,k]).sum()>=672][:3]
                if near:
                    z=pd.DataFrame(y[near,:,k].T).shift(a.delay_quarters); n=z.median(axis=1);fs[tag+'_peer']=n/sc;fs[tag+'_peer_cov']=z.notna().mean(axis=1)
                else:fs[tag+'_peer']=np.nan;fs[tag+'_peer_cov']=0.
        for v,p in weather.items():
            # Co-located weather when available, otherwise network weather median. Observations only.
            w=p.shift(a.delay_quarters); isdir='direction' in v.lower()
            if isdir:
                for name,func in [('sin',np.sin),('cos',np.cos)]:
                    z=func(w*np.pi/180);base=z.median(axis=1);fs['weather_'+slug(v)+'_'+name]=(z[s].combine_first(base) if s in z else base).ffill(limit=8)
            else:
                base=w.median(axis=1);fs['weather_'+slug(v)]=(w[s].combine_first(base) if s in w else base).ffill(limit=8)
        if external is not None:
            for c in external:fs['external_'+c]=external[c].to_numpy()
        # Ensure positional alignment: Series from raw are RangeIndex, weather uses datetime index.
        f=pd.DataFrame({k:np.asarray(v,dtype=np.float32) if not np.isscalar(v) else np.full(T,v,dtype=np.float32) for k,v in fs.items()}); names=list(f.columns)
        if X is None:X=np.empty((S,T,len(names)),dtype=np.float32)
        X[i]=f.replace([np.inf,-np.inf],np.nan).clip(-1e5,1e5).to_numpy(np.float32);del f,fs
    pd.DataFrame(roster_rows).to_csv(out/'sensor_roster.csv',index=False)
    wc=[]
    for j,n in enumerate(names):
        if n.startswith(('weather_','external_')):
            for split,(lo,hi) in SPLITS.items():
                z=X[:,(GRID>=lo)&(GRID<hi),j];wc.append(dict(feature=n,split=split,finite_fraction=float(np.isfinite(z).mean())))
    pd.DataFrame(wc,columns=['feature','split','finite_fraction']).to_csv(out/'weather_feature_coverage.csv',index=False)
    print('Arrays:',X.shape,'weather channels',sum(n.startswith(('weather_','external_')) for n in names),'located sensors',sum(bool(x) for x in peerlist.values()),flush=True)
    return roster,y,last,scale,eligible,quality,mase,X,names

def origins(eligible,split,stride,window=1):
    lo,hi=SPLITS[split]; start=max(GRID.searchsorted(lo),window-1);stop=GRID.searchsorted(hi)-int(max(LEADS));p=np.arange(start,stop,stride); s,t=np.where(eligible[:,p,:].any(axis=2));return np.column_stack([s,p[t]]).astype('int32')

def targets(y,last,scale,eligible,pairs):
    s,t=pairs.T; actual=y[s[:,None],t[:,None]+LEADS[None,:],:]; mask=np.isfinite(actual)&eligible[s,t,None,:]; sc=scale[s,t,None,:]; base=last[s,t,None,:]; norm=np.where(mask,(actual-base)/sc,np.nan);return norm.astype('float32'),mask

def neural(X,y,last,scale,eligible,a,out):
    import torch
    from torch import nn
    from torch.utils.data import Dataset,DataLoader
    torch.set_num_threads(a.threads);device=torch.device(a.device);V=y.shape[-1]; C=X.shape[-1]
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    configs=[(6,.001,50),(12,.0005,100),(24,.001,100),(48,.0001,200)]
    if a.quick_neural:configs=[(6,.001,20),(12,.0005,40)]
    if a.full_grid:configs=[(w,lr,e) for w in [6,12,24,48] for lr in [.001,.0005,.0001] for e in [50,100,200]]
    if a.max_epochs:configs=[(w,lr,min(e,a.max_epochs)) for w,lr,e in configs]
    if a.smoke:configs=[(6,.001,2)]
    rng=np.random.default_rng(SEED); train=origins(eligible,'train',a.train_stride,192);tune=origins(eligible,'tune',a.tune_stride,192)
    def cap(p,n):return p[np.sort(rng.choice(len(p),n,replace=False))] if len(p)>n else p
    train=cap(train,a.max_neural_origins);tune=cap(tune,a.max_tune_origins)
    train_y,train_m=targets(y,last,scale,eligible,train); tune_y,tune_m=targets(y,last,scale,eligible,tune);good=train_m.any((1,2));train,train_y,train_m=train[good],train_y[good],train_m[good];good=tune_m.any((1,2));tune,tune_y,tune_m=tune[good],tune_y[good],tune_m[good]
    if not len(train) or not len(tune):raise ValueError('No joint neural training/tuning targets')
    sample=X[train[:,0],train[:,1]];mu=np.nan_to_num(np.nanmedian(sample,axis=0),nan=0);sd=np.nanmedian(np.abs(sample-mu),axis=0)*1.4826;sd=np.where(np.isfinite(sd)&(sd>1e-3),sd,1.).astype('float32');mu=mu.astype('float32')
    bounds=np.nanquantile(train_y,[.001,.999],axis=0);low=np.minimum(np.nan_to_num(bounds[0],nan=0),0).astype('float32');high=np.maximum(np.nan_to_num(bounds[1],nan=0),0).astype('float32');lo_t=torch.tensor(low,device=device);hi_t=torch.tensor(high,device=device)
    # Equalise pollutant loss contribution, not the concentration unit. Training targets only.
    count=train_m.sum((0,1));weight=np.where(count>0,count.max()/np.maximum(count,1),0);weight=np.minimum(weight,10).astype('float32');tw=torch.tensor(weight,device=device)
    class DS(Dataset):
        def __init__(self,p,w,yy=None,mm=None):self.p=p;self.w=w;self.yy=yy;self.mm=mm
        def __len__(self):return len(self.p)
        def __getitem__(self,i):
            s,t=self.p[i];z=X[s,t-self.w+1:t+1];missing=~np.isfinite(z);z=np.clip((z-mu)/sd,-12,12);z=np.concatenate([np.nan_to_num(z,nan=0),missing],axis=-1).astype('float32')
            if self.yy is None:return z
            return z,np.nan_to_num(self.yy[i],nan=0),self.mm[i]
    class Net(nn.Module):
        def __init__(self,kind):
            super().__init__();self.kind=kind;self.head=nn.Linear(32,len(LEADS)*V)
            if kind=='CNN_LSTM':self.conv=nn.Conv1d(2*C,32,3);self.rnn=nn.LSTM(32,32,batch_first=True)
            else:
                self.layers=nn.ModuleList([nn.Conv1d(2*C if i==0 else 32,32,3,dilation=d) for i,d in enumerate([1,2,4,8,16,32,64])])
            nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias) # start at persistence
        def forward(self,z):
            z=z.transpose(1,2)
            if self.kind=='CNN_LSTM':z=torch.relu(self.conv(nn.functional.pad(z,(2,0)))).transpose(1,2);z,_=self.rnn(z);z=z[:,-1]
            else:
                for c,d in zip(self.layers,[1,2,4,8,16,32,64]):
                    h=torch.relu(c(nn.functional.pad(z,(2*d,0))));z=(h+z)*.70710678 if z.shape[1]==h.shape[1] else h
                z=z[:,:,-1]
            return self.head(z).reshape(-1,len(LEADS),V)
    allq=np.concatenate([origins(eligible,sp,a.eval_stride,192) for sp in ['selection','calibration','test']]);preds={};logs=[]; choices=[]
    for kind in ['CNN_LSTM','TCN']:
        best=float('inf');chosen=None
        for window,lr,epochs in configs:
            torch.manual_seed(SEED);w=window*4;net=Net(kind).to(device);opt=torch.optim.AdamW(net.parameters(),lr=lr);tr=DataLoader(DS(train,w,train_y,train_m),batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(SEED));va=DataLoader(DS(tune,w,tune_y,tune_m),batch_size=a.batch_size);localbest=float('inf');state=None;stale=0;bestep=0
            for ep in range(1,epochs+1):
                net.train();tl=0.;tn=0.
                for z,b,m in tr:
                    z,b,m=z.to(device),b.to(device),m.to(device);pr=net(z);den=(m*tw).sum().clamp(min=1);loss=(torch.abs(pr-b)*m*tw).sum()/den;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();tl+=float(loss.detach())*float(den);tn+=float(den)
                net.eval();vl=0.;vn=0.
                with torch.no_grad():
                    for z,b,m in va:
                        z,b,m=z.to(device),b.to(device),m.to(device);vl+=float((torch.abs(torch.maximum(lo_t,torch.minimum(hi_t,net(z)))-b)*m*tw).sum());vn+=float((m*tw).sum())
                val=vl/max(vn,1);logs.append(dict(model=kind,window_hours=window,learning_rate=lr,max_epochs=epochs,epoch=ep,train_loss=tl/max(tn,1),tune_loss=val));pd.DataFrame(logs).to_csv(out/'neural_learning_curves.csv',index=False);print(kind,window,lr,'epoch',ep,'tune',round(val,5),flush=True)
                if val<localbest-1e-5:localbest=val;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0;bestep=ep
                else:stale+=1
                if stale>=a.patience:break
            if state is not None and localbest<best:best=localbest;chosen=(w,lr,epochs,bestep,state)
        if chosen is None:raise RuntimeError('Neural training produced no finite validation checkpoint')
        w,lr,epochs,ep,state=chosen;net=Net(kind).to(device);net.load_state_dict(state);net.eval();pr=[]
        with torch.no_grad():
            for z in DataLoader(DS(allq,w),batch_size=a.batch_size):pr.append(net(z.to(device)).cpu().numpy())
        pred=np.clip(np.concatenate(pr),low,high);s,t=allq.T;pred=np.maximum(0,last[s,t,None,:]+pred*scale[s,t,None,:]);preds[kind]=pred.astype('float32');choices.append(dict(model=kind,window_hours=w//4,learning_rate=lr,max_epochs=epochs,best_epoch=ep,tune_loss=best,training_origins=len(train),tune_origins=len(tune)));torch.save(dict(state=state,window=w,mu=mu,sd=sd,variables=a.variables,leads=LEADS.tolist(),residual_low=low,residual_high=high),out/f'{kind}_checkpoint.pt')
    pd.DataFrame(choices).to_csv(out/'neural_selected.csv',index=False)
    return allq,preds

def pairs_for(eligible,k,split,stride):
    lo,hi=SPLITS[split];p=np.arange(max(192,GRID.searchsorted(lo)),GRID.searchsorted(hi)-max(LEADS),stride);s,j=np.where(eligible[:,p,k]);return np.column_stack([s,p[j]]).astype('int32'),p

def score_variable(k,v,roster,y,last,scale,eligible,quality,mase,X,names,neural_q,neural_pred,a,out):
    records=[];coverage=[];trainlog=[];selection=[];intervals=[];tag=slug(v); all_models=None
    tr,_=pairs_for(eligible,k,'train',a.train_stride); te=[]
    for split in ['selection','calibration','test']:
        pp,scheduled=pairs_for(eligible,k,split,a.eval_stride);te.append((split,pp,scheduled))
    if not len(tr):raise ValueError(f'{v}: no eligible training origins')
    # Direct model per target pollutant and exact lead. Feature ablations use identical observations.
    context=[j for j,n in enumerate(names) if not n.startswith(('weather_','external_'))];local=[j for j,n in enumerate(names) if n.startswith(tag+'_') and not n.endswith(('_peer','_peer_cov'))]+list(range(4));local=sorted(set(local));quality_free=[j for j in context if not names[j].endswith(('_coverage','_drift','_spike','_peer_cov'))]; no_spatial=[j for j in context if not names[j].endswith(('_peer','_peer_cov'))]
    specs=[('Global_univariate',local,False,False),('Global_multivariate',no_spatial,False,False),('Global_spatial_quality',context,False,False),('Global_without_quality',quality_free,False,False),('Global_residual',context,True,True)]
    if len(context)<len(names):specs.append(('Global_weather',list(range(len(names))),True,True))
    if a.no_spatial or not any(n.endswith('_peer') and np.isfinite(X[:,:,j]).any() for j,n in enumerate(names)):specs=[z for z in specs if z[0]!='Global_spatial_quality']
    # Global residual uses causal recent concentration as offset. No targets from later periods enter fitting.
    for j,lead in enumerate(LEADS):
        si,ti=tr.T;target=y[si,ti+lead,k];good=np.isfinite(target);si=si[good];ti=ti[good];target=target[good];sc=scale[si,ti,k];base=last[si,ti,k];norm=target/sc; x=X[si,ti];recency=np.maximum(.05,2**(-(GRID.searchsorted(OCT)-ti)/(96*90)))
        if len(x)<50:raise ValueError(f'{v} lead {lead}: insufficient training targets')
        chunks=[];qindex=[]
        for split,pp,scheduled in te:
            s,t=pp.T;actual=y[s,t+lead,k];b=last[s,t,k];daily=y[s,t+lead-96,k];weekly=y[s,t+lead-672,k];q=pd.DataFrame(dict(variable=v,sensor=np.asarray(roster)[s],split=split,origin=GRID[t],target=GRID[t+lead],lead_minutes=int(lead*15),actual=actual,Persistence=b,Seasonal_daily=np.where(np.isfinite(daily),daily,b),Seasonal_weekly=np.where(np.isfinite(weekly),weekly,b),scale=scale[s,t,k],mase_scale=mase[s,t,k],quality_ratio=quality[s,t,k]));chunks.append(q);qindex.append(pp)
            for ii,sensor in enumerate(roster):
                if not np.isfinite(y[ii,GRID<OCT,k]).sum()>=672:continue
                elig=eligible[ii,scheduled,k];obs=np.isfinite(y[ii,scheduled+lead,k]);coverage.append(dict(variable=v,sensor=sensor,split=split,lead_minutes=int(lead*15),scheduled=len(scheduled),observed=int(obs.sum()),eligible=int(elig.sum()),scored=int((obs&elig).sum())))
        q=pd.concat(chunks,ignore_index=True);qp=np.concatenate(qindex);s,t=qp.T;qx=X[s,t];qsc=q.scale.to_numpy();qb=q.Persistence.to_numpy();models=['Persistence','Seasonal_daily','Seasonal_weekly']
        if not len(q):raise ValueError(f'{v}: no evaluation origins')
        for name,ix,res,weighted in specs:
            if not ix:continue
            model=LGBMRegressor(objective='regression_l1',n_estimators=a.trees,learning_rate=.05,num_leaves=31,min_child_samples=40,n_jobs=a.threads,verbosity=-1,random_state=SEED)
            model.fit(x[:,ix],norm-base/sc if res else norm,sample_weight=recency if weighted else None)
            with warnings.catch_warnings():warnings.simplefilter('ignore');pred=model.predict(qx[:,ix])
            q[name]=np.maximum(0,pred*qsc+(qb if res else 0));models.append(name);trainlog.append(dict(variable=v,lead_minutes=lead*15,model=name,n_training=len(x),sensor='GLOBAL',status='trained'))
        # Sensor-specific regularised residual Ridge. Bound predictions using training-only quantiles.
        q['Local_Ridge']=q.Global_residual.astype('float64');q['Local_Ridge_fallback']=True;models.append('Local_Ridge')
        for ii,sensor in enumerate(roster):
            mask=si==ii; qm=s==ii; n=int(mask.sum())
            if n<200 or not qm.any():trainlog.append(dict(variable=v,lead_minutes=lead*15,model='Local_Ridge',sensor=sensor,n_training=n,status='global_fallback'));continue
            xx=x[mask][:,context];qq=qx[qm][:,context];use=np.isfinite(xx).any(axis=0);xx=xx[:,use];qq=qq[:,use];lo,hi=np.nanquantile(xx,[.005,.995],axis=0);xx=np.nan_to_num(np.clip(xx,lo,hi),nan=0);qq=np.nan_to_num(np.clip(qq,lo,hi),nan=0);yt=norm[mask]-base[mask]/sc[mask];mod=make_pipeline(StandardScaler(),Ridge(alpha=30));mod.fit(xx,yt);pr=mod.predict(qq);pr=np.clip(pr,*np.quantile(yt,[.005,.995]));q.loc[qm,'Local_Ridge']=np.maximum(0,qb[qm]+pr*qsc[qm]);q.loc[qm,'Local_Ridge_fallback']=False;trainlog.append(dict(variable=v,lead_minutes=lead*15,model='Local_Ridge',sensor=sensor,n_training=n,status='trained'))
        if neural_pred:
            # Join by unique sensor/origin integer key; same exact targets for trees and neural networks.
            lookup=pd.Index(neural_q[:,0].astype('int64')*T+neural_q[:,1]);qi=lookup.get_indexer(s.astype('int64')*T+t)
            if (qi<0).any():raise ValueError('Neural query keys do not cover common cohort')
            for name,pr in neural_pred.items():q[name]=pr[qi,j,k];models.append(name)
        if not np.isfinite(q[models].to_numpy()).all():raise ValueError(f'{v}: nonfinite predictions; no silent exclusions')
        # October 16–23 only: pooled normalised validation losses, shrunk sensor-specific losses.
        vv=q[(q.split=='selection')&q.actual.notna()];pooled={m:float(((vv[m]-vv.actual).abs()/vv.scale).groupby(vv.sensor).mean().mean()) for m in models};valid=bool(len(vv)) and all(np.isfinite(list(pooled.values())))
        q['Validation_ensemble']=q.Persistence.astype('float64');q['Validation_selected']=q.Persistence.astype('float64')
        for sensor in roster:
            z=vv[vv.sensor==sensor];n=len(z);qm=q.sensor==sensor
            if not qm.any():continue
            if valid:
                loss={m:(n*float(((z[m]-z.actual).abs()/z.scale).mean())+96*pooled[m])/(n+96) if n else pooled[m] for m in models};best=min(models,key=lambda m:loss[m]);den=max(loss['Persistence'],.001);keep=sorted([m for m in models if loss[m]<=1.05*den],key=lambda m:loss[m])[:3];keep=list(dict.fromkeys(keep+['Persistence']));w=np.array([np.exp(-5*(loss[m]-loss[best])/den) if m in keep else 0 for m in models]);w=w/w.sum()
            else:best='Persistence';w=np.array([float(m==best) for m in models])
            q.loc[qm,'Validation_selected']=q.loc[qm,best];q.loc[qm,'Validation_ensemble']=q.loc[qm,models].to_numpy()@w;selection.append(dict(variable=v,sensor=sensor,lead_minutes=lead*15,n_selection=n,selected=best,weights=json.dumps(dict(zip(models,w)))))
        # Independent October 24–31 empirical residual calibration. No test outcomes used.
        c=q[(q.split=='calibration')&q.actual.notna()].copy();c['err']=(c.Validation_ensemble-c.actual).abs()/c.scale;pool=c.err.dropna().to_numpy();q['PI90_lower']=np.nan;q['PI90_upper']=np.nan
        for sensor in roster:
            qm=q.sensor==sensor;z=c.loc[c.sensor==sensor,'err'].dropna().to_numpy();use=z if len(z)>=96 else pool;n=len(use);r=np.sort(use)[min(n-1,int(np.ceil((n+1)*.9))-1)] if n else np.nan;width=r*q.loc[qm,'scale'];q.loc[qm,'PI90_lower']=np.maximum(0,q.loc[qm,'Validation_ensemble']-width);q.loc[qm,'PI90_upper']=q.loc[qm,'Validation_ensemble']+width;intervals.append(dict(variable=v,sensor=sensor,lead_minutes=lead*15,n_sensor_calibration=len(z),n_used=n,source='sensor' if len(z)>=96 else 'pooled',normalised_radius=r))
        models+=['Validation_selected','Validation_ensemble'];all_models=models if all_models is None else all_models
        if models!=all_models:raise ValueError('Unexpected model roster change')
        records.append(q);print(v,'lead',lead*15,'minutes',len(x),'training targets',len(q),'forecast rows',flush=True)
    q=pd.concat(records,ignore_index=True);q.to_csv(out/f'predictions_{tag}.csv.gz',index=False,compression='gzip');pd.DataFrame(selection).to_csv(out/f'selection_{tag}.csv',index=False);pd.DataFrame(intervals).to_csv(out/f'interval_calibration_{tag}.csv',index=False)
    return evaluate(q,all_models,pd.DataFrame(coverage),pd.DataFrame(trainlog))

def evaluate(q,models,cov,train):
    q=q[q.actual.notna()].copy();keys=['variable','split','lead_minutes','sensor']; rows=[]
    for model in models:
        z=q[keys+['actual','mase_scale']].copy();z['ae']=(q[model]-q.actual).abs();z['se']=z.ae**2;z['scaled']=z.ae/z.mase_scale.where(z.mase_scale>0);z['bias']=q[model]-q.actual
        b=z.groupby(keys).agg(n=('actual','size'),MAE=('ae','mean'),MSE=('se','mean'),MASE=('scaled','mean'),bias=('bias','mean'),sum_error=('ae','sum'),sum_actual=('actual','sum')).reset_index();b['RMSE']=np.sqrt(b.MSE);b['WAPE']=100*b.sum_error/b.sum_actual.where(b.sum_actual>0);b['model']=model;rows.append(b)
    s=pd.concat(rows,ignore_index=True);g=['variable','split','lead_minutes','model'];m=s.groupby(g).agg(MAE=('MAE','mean'),RMSE=('RMSE','mean'),WAPE=('WAPE','mean'),MASE=('MASE','mean'),bias=('bias','mean'),n_sensors=('sensor','nunique'),n_predictions=('n','sum'),n_WAPE_sensors=('WAPE','count'),sum_error=('sum_error','sum'),sum_actual=('sum_actual','sum')).reset_index();m['pooled_WAPE']=100*m.sum_error/m.sum_actual.where(m.sum_actual>0);m=m.merge(cov.groupby(g[:3])[['scheduled','observed','eligible','scored']].sum().reset_index(),on=g[:3]);m['coverage_pct']=100*m.scored/m.scheduled.where(m.scheduled>0)
    if not (m.scored==m.n_predictions).all():raise ValueError('Common evaluation counts mismatch')
    if q.duplicated(['variable','sensor','origin','lead_minutes']).any():raise ValueError('Duplicate forecast keys')
    if not ((q.target-q.origin).dt.total_seconds()==q.lead_minutes*60).all():raise ValueError('Incorrect exact lead')
    ref=m[m.model=='Persistence'][g[:3]+['MAE']].rename(columns={'MAE':'persistence_MAE'});m=m.merge(ref,on=g[:3]);m['skill_pct']=100*(1-m.MAE/m.persistence_MAE.where(m.persistence_MAE>0));pairs=[];rng=np.random.default_rng(SEED)
    for (v,split,lead),z in s.groupby(g[:3]):
        wide=z.pivot(index='sensor',columns='model',values='MAE');
        for model in models:
            if model=='Persistence':continue
            d=(wide[model]-wide.Persistence).dropna().to_numpy();n=len(d);lo,hi=np.quantile(d[rng.integers(0,n,(2000,n))].mean(axis=1),[.025,.975]) if n>=2 else (np.nan,np.nan);pairs.append(dict(variable=v,split=split,lead_minutes=lead,model=model,reference='Persistence',n_sensors=n,delta_MAE=d.mean() if n else np.nan,CI95_low=lo,CI95_high=hi))
        if 'CNN_LSTM' in models and 'TCN' in models:
            d=(wide.CNN_LSTM-wide.TCN).dropna().to_numpy();n=len(d);lo,hi=np.quantile(d[rng.integers(0,n,(2000,n))].mean(axis=1),[.025,.975]) if n>=2 else (np.nan,np.nan);pairs.append(dict(variable=v,split=split,lead_minutes=lead,model='CNN_LSTM',reference='TCN',n_sensors=n,delta_MAE=d.mean() if n else np.nan,CI95_low=lo,CI95_high=hi))
    # Empirical test interval coverage and width; no claims of distribution-free coverage under dependence.
    z=q[q.PI90_lower.notna()&q.PI90_upper.notna()].copy();z['covered']=z.actual.between(z.PI90_lower,z.PI90_upper);z['width']=z.PI90_upper-z.PI90_lower;interval=z.groupby(keys).agg(n=('covered','size'),coverage90=('covered','mean'),mean_width=('width','mean')).reset_index()
    q['quality_group']=np.where(q.quality_ratio>=5,'high_vs_recent_median','other_or_missing');q['ae_ensemble']=(q.Validation_ensemble-q.actual).abs();q['ae_persistence']=(q.Persistence-q.actual).abs();quality=q.groupby(keys+['quality_group']).agg(n=('actual','size'),MAE_ensemble=('ae_ensemble','mean'),MAE_persistence=('ae_persistence','mean')).reset_index()
    return {'matched_summary':m,'sensor_summary':s,'paired_comparisons':pd.DataFrame(pairs),'coverage':cov,'training_log':train,'interval_coverage':interval,'quality_stratified':quality}

def figures(out,summary):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    z=summary[summary.split=='test'];vs=z.variable.unique();models=[m for m in ['Persistence','Global_residual','Global_weather','CNN_LSTM','TCN','Validation_ensemble'] if m in set(z.model)];cols=min(3,len(vs));nrow=int(np.ceil(len(vs)/cols));fig,axes=plt.subplots(nrow,cols,figsize=(4.3*cols,3.2*nrow),squeeze=False)
    for ax,v in zip(axes.flat,vs):
        for model in models:
            d=z[(z.variable==v)&(z.model==model)].sort_values('lead_minutes');ax.plot(d.lead_minutes,d.MAE,marker='o',label=model)
        ax.set_title(v);ax.set_xlabel('Exact lead (min)');ax.set_ylabel('Sensor-balanced MAE');ax.set_xticks([15,30,60,120,180]);ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(vs):]:ax.set_visible(False)
    h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=min(3,len(l)),fontsize=8);fig.tight_layout(rect=[0,.15 if nrow==1 else .08,1,1]);fig.savefig(out/'quarter_MAE.pdf');fig.savefig(out/'quarter_MAE.png',dpi=220);plt.close(fig)
    w=z[z.model=='Validation_ensemble'].pivot(index='variable',columns='lead_minutes',values='WAPE');fig,ax=plt.subplots(figsize=(6,max(3,len(w)*.5)));im=ax.imshow(w.to_numpy(),aspect='auto',cmap='viridis_r');ax.set_xticks(range(len(w.columns)),w.columns);ax.set_yticks(range(len(w)),w.index);ax.set_xlabel('Exact lead (min)');ax.set_title('Ensemble sensor-balanced WAPE (%)');fig.colorbar(im,ax=ax)
    for i in range(len(w)):
        for j in range(len(w.columns)):
            v=w.iloc[i,j];ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if im.norm(v)>.55 else 'black')
    fig.tight_layout();fig.savefig(out/'quarter_WAPE.pdf');fig.savefig(out/'quarter_WAPE.png',dpi=220);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=Path('data/archive'));p.add_argument('--out-dir',type=Path);p.add_argument('--variables',nargs='+',choices=VARS,default=VARS);p.add_argument('--weather-vars',nargs='+',default=WEATHER);p.add_argument('--fetch-weather',action='store_true');p.add_argument('--weather-csv',type=Path);p.add_argument('--no-neural',action='store_true');p.add_argument('--no-spatial',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--full-grid',action='store_true');p.add_argument('--quick-neural',action='store_true');p.add_argument('--max-epochs',type=int,default=0,help='Optional cap for every neural trial; 0 uses trial maximum');p.add_argument('--threads',type=int,default=4);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--trees',type=int,default=120);p.add_argument('--train-stride',type=int,default=12);p.add_argument('--tune-stride',type=int,default=4);p.add_argument('--eval-stride',type=int,default=1);p.add_argument('--max-neural-origins',type=int,default=12000);p.add_argument('--max-tune-origins',type=int,default=3000);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--patience',type=int,default=15);p.add_argument('--delay-quarters',type=int,choices=[0,1,2,3],default=1);a=p.parse_args();a.variables=list(dict.fromkeys(a.variables));a.weather_vars=list(dict.fromkeys(a.weather_vars))
    if min(a.threads,a.trees,a.train_stride,a.tune_stride,a.eval_stride,a.max_neural_origins,a.max_tune_origins,a.batch_size,a.patience)<1:p.error('Positive numeric parameters required')
    if a.max_epochs<0 or (a.quick_neural and a.full_grid):p.error('Use either --quick-neural or --full-grid; max epochs must be nonnegative')
    if set(a.variables)&set(a.weather_vars):p.error('Pollutants cannot also be weather variables')
    if a.smoke:a.variables=a.variables[:2];a.trees=5;a.train_stride=max(96,a.train_stride);a.tune_stride=max(24,a.tune_stride);a.eval_stride=max(24,a.eval_stride);a.max_neural_origins=min(256,a.max_neural_origins);a.max_tune_origins=min(128,a.max_tune_origins);a.fetch_weather=False
    if not a.no_neural:
        try:import torch
        except ImportError:raise SystemExit('Install PyTorch or explicitly use --no-neural')
    out=a.out_dir or Path(tempfile.mkdtemp(prefix='quarter_forecast_',dir=Path.cwd()));out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    print('Output:',out,'\nData:',a.data_dir.resolve(),flush=True)
    metadata=dict(args=vars(a),splits=SPLITS,lead_minutes=(LEADS*15).tolist(),forecast_target='quarter-ending observed mean; exact lead, not hourly mean',measurement_delay_minutes=a.delay_quarters*15,weather='observed historical weather only; archive delay assumed; no future observed weather',exploratory_november_reuse=True,smoke_not_scientific=a.smoke,script_sha256=sha(Path(__file__)))
    (out/'run_metadata.json').write_text(json.dumps(metadata,default=str,indent=2));panels,weather,coords=load_archives(a,out);roster,y,last,scale,eligible,quality,mase,X,names=make_arrays(panels,weather,coords,a,out);metadata['weather_variables_loaded']=list(weather);metadata['feature_names']=names;metadata['n_sensors']=len(roster);metadata['weather_csv_sha256']=sha(a.weather_csv) if a.weather_csv else None;(out/'run_metadata.json').write_text(json.dumps(metadata,default=str,indent=2));del panels,weather;gc.collect()
    # Compact sequence channels preserve joint pollutant, quality, spatial and weather context
    # without repeating every long-lag/rolling tree feature at each sequence timestep.
    neural_names=[n for n in names if not ('_lag' in n or '_mean' in n)]
    if not a.no_neural:
        print('Neural sequence channels:',len(neural_names),flush=True)
        metadata['neural_feature_names']=neural_names;(out/'run_metadata.json').write_text(json.dumps(metadata,default=str,indent=2));nq,npred=neural(X[:,:,[names.index(n) for n in neural_names]],y,last,scale,eligible,a,out)
    else:nq,npred=None,{}
    results={}
    for k,v in enumerate(a.variables):
        tables=score_variable(k,v,roster,y,last,scale,eligible,quality,mase,X,names,nq,npred,a,out)
        for name,table in tables.items():results.setdefault(name,[]).append(table);pd.concat(results[name],ignore_index=True).to_csv(out/(name+'.csv'),index=False)
        m=tables['matched_summary'];print(m[(m.split=='test')&m.lead_minutes.isin([120,180])&m.model.isin(['Persistence','CNN_LSTM','TCN','Validation_ensemble'])][['variable','lead_minutes','model','MAE','WAPE','skill_pct','coverage_pct']].to_string(index=False),flush=True)
    summary=pd.concat(results['matched_summary'],ignore_index=True)
    if not a.no_neural:
        b=summary[(summary.split=='test')&summary.model.isin(['CNN_LSTM','TCN'])].pivot(index=['variable','lead_minutes'],columns='model',values=['MAE','WAPE','skill_pct']);b.columns=['_'.join(c) for c in b.columns];b=b.reset_index();b['CNN_LSTM_minus_TCN_MAE']=b.MAE_CNN_LSTM-b.MAE_TCN;b.to_csv(out/'neural_comparison.csv',index=False)
    figures(out,summary);(out/'SUCCESS.txt').write_text('All requested pollutants and exact leads completed.\n');print('Finished:',out,flush=True)
if __name__=='__main__':main()
