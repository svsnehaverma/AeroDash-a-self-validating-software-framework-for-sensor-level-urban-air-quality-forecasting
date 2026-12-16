#!/usr/bin/env python3
"""Causal forecast-publication replay, software fault simulation and component benchmarks."""
import argparse, gzip, hashlib, json, os, platform, resource, tempfile, time, zipfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd

VARS=['PM1','PM2.5','PM10','CO','PM 4','NO','NOx','NO2','O3']
LEADS=[60,120,180]; BASE='Validation_ensemble'; REF='Persistence'
CANDIDATES=[BASE,REF,'Global_weather','Global_residual','Global_multivariate','CNN_LSTM','TCN']
POLICIES=['publish_all','fixed_MAPE20','fixed_WAPE20','adaptive_gate','uncertainty_gate','adaptive_reweight_all','adaptive_fallback']
SCENARIOS=['clean','ensemble_outage','telemetry_outage','all_forecasts_outage','feedback_delay','level_shift']
Q=15*60*10**9

def slug(v):return v.replace(' ','_')
class Source:
    def __init__(self,p):
        self.p=Path(p);self.z=None;self.prefix=''
        if self.p.is_file():
            self.z=zipfile.ZipFile(self.p); hits=[x for x in self.z.namelist() if x.endswith('/run_metadata.json') or x=='run_metadata.json'];
            if len(hits)!=1:raise ValueError('Expected exactly one result directory in ZIP')
            self.prefix=hits[0][:-len('run_metadata.json')]
        self.meta=json.loads(self.read('run_metadata.json'))
        self.read('SUCCESS.txt')
    def read(self,name):
        return self.z.read(self.prefix+name) if self.z else (self.p/name).read_bytes()
    @contextmanager
    def open(self,name):
        with (self.z.open(self.prefix+name) if self.z else (self.p/name).open('rb')) as f:
            if name.endswith('.gz'):
                with gzip.GzipFile(fileobj=f) as g:yield g
            else:yield f
    def csv(self,name,**kw):
        with self.open(name) as f:return pd.read_csv(f,**kw)
    def close(self):
        if self.z:self.z.close()

def ts(x):return pd.to_datetime(x,utc=True)
def window_stats(origin,available,actual,pred,scale,window,min_count):
    """Past-only errors; observation becomes usable at target + availability delay."""
    order=np.argsort(available,kind='stable'); av=available[order]; y=actual[order]; p=pred[order]; sc=scale[order]
    good=np.isfinite(y)&np.isfinite(p); nonzero=good&(np.abs(y)>1e-8); normal=good&np.isfinite(sc)&(sc>0)
    e=np.abs(y-p); fields=np.column_stack([good,np.where(good,e,0),np.where(good,np.abs(y),0),nonzero,np.divide(e,np.abs(y),out=np.zeros_like(e),where=nonzero),normal,np.divide(e,sc,out=np.zeros_like(e),where=normal)])
    cs=np.vstack([np.zeros((1,fields.shape[1])),np.cumsum(fields,axis=0)]); hi=np.searchsorted(av,origin,side='right');lo=np.searchsorted(av,origin-window,side='right'); a=cs[hi]-cs[lo]
    def ratio(num,den,n):return np.divide(num,den,out=np.full(len(origin),np.nan),where=(den>1e-12)&(n>=min_count))
    return a[:,0],100*ratio(a[:,1],a[:,2],a[:,0]),100*ratio(a[:,4],a[:,3],a[:,3]),ratio(a[:,6],a[:,5],a[:,5])

def run_stream(g,delay,window,min_count,scenario='clean',start=None,end=None,quantile=.8):
    g=g.sort_values('origin').reset_index(drop=True);o=g.origin.astype('datetime64[ns, UTC]').astype('int64').to_numpy();t=g.target.astype('datetime64[ns, UTC]').astype('int64').to_numpy();test=g.split.eq('test').to_numpy();cal=g.split.eq('calibration').to_numpy()
    y=g.actual.to_numpy(float).copy();sc=g.scale.to_numpy(float);quality=g.quality_ratio.to_numpy(float);base=g[BASE].to_numpy(float).copy();persist=g[REF].to_numpy(float).copy();width=(g.PI90_upper-g.PI90_lower).to_numpy(float)/np.maximum(sc,1e-8)
    event=(o>=start)&(o<end)&test if start is not None else np.zeros(len(g),bool)
    changed=(t>=start)&(t<end)&test if start is not None else event
    av=t+delay; telemetry=np.ones(len(g),bool); available_all=np.ones(len(g),bool)
    if scenario=='feedback_delay':av=av+np.where(changed,8*Q,0)
    if scenario=='level_shift':y[changed]=y[changed]*2.0
    if scenario=='ensemble_outage':base[event]=np.nan
    if scenario=='telemetry_outage':telemetry[event]=False
    if scenario=='all_forecasts_outage':available_all[event]=False
    # On replayed telemetry failure, do not let any blocked forecast be learned as if it were issued.
    valid=telemetry&available_all
    def stats(p):return window_stats(o,av,y,np.where(valid,p,np.nan),sc,window,min_count)
    n,wape,mape,risk=stats(base)
    # thresholds use only calibration scores, not test outcomes. PI calibration is pre-existing.
    def threshold(x):
        z=x[cal&np.isfinite(x)];return float(np.quantile(z,quantile)) if len(z)>=min_count else np.nan
    gate=threshold(risk);width_limit=threshold(width)
    # Causal online model selection/reweighting. Candidate scores use only mature feedback.
    names=[m for m in CANDIDATES if m in g];p=np.column_stack([base if m==BASE else g[m].to_numpy(float) for m in names]);p[~valid,:]=np.nan
    scores=np.column_stack([stats(p[:,i])[3] for i in range(len(names))]);prior=[]
    sel=g.split.eq('selection').to_numpy()
    for i in range(len(names)):
        ix=sel&np.isfinite(y)&np.isfinite(p[:,i])&(sc>0);prior.append(np.mean(np.abs(y[ix]-p[ix,i])/sc[ix]) if ix.any() else np.nan)
    prior=np.array(prior);scores=np.where(np.isfinite(scores),.8*scores+.2*prior,prior);scores=np.where(np.isfinite(p)&np.isfinite(scores),scores,np.inf)
    best=np.argmin(scores,axis=1);best_score=scores[np.arange(len(g)),best];best_name=np.asarray(names)[best];candidate=p[np.arange(len(g)),best];candidate[~np.isfinite(best_score)]=np.nan
    # Convex online ensemble (only finite candidate scores, no future target).
    delta=np.full_like(scores,np.inf); np.subtract(scores,best_score[:,None],out=delta,where=np.isfinite(scores)&np.isfinite(best_score[:,None]));weights=np.exp(-5*delta/np.where(np.isfinite(best_score[:,None]),np.maximum(best_score[:,None],.01),1.));weights[~np.isfinite(weights)]=0;den=weights.sum(axis=1);adapt=np.divide((np.nan_to_num(p,nan=0)*weights).sum(axis=1),den,out=np.full(len(g),np.nan),where=den>0)
    # Drift alarm is a retraining REQUEST, not a claim of model retraining.
    drift=np.isfinite(risk)&np.isfinite(gate)&(risk>1.5*max(gate,1e-8)); bad_quality=np.isfinite(quality)&(quality>=5)
    request=drift&~np.r_[False,drift[:-1]]
    common=valid&np.isfinite(base); adapt_valid=valid&np.isfinite(adapt)
    gates={'publish_all':common,'fixed_MAPE20':common&(mape<=20),'fixed_WAPE20':common&(wape<=20),'adaptive_gate':common&(risk<=gate),'uncertainty_gate':common&(risk<=gate)&(width<=width_limit)&np.isfinite(quality)&~bad_quality,'adaptive_reweight_all':adapt_valid,'adaptive_fallback':adapt_valid}
    out=[]
    for pol,mask in gates.items():
        adaptive=pol in ['adaptive_fallback','adaptive_reweight_all'];pred=adapt if adaptive else base
        # Fallback is a dynamic ensemble; policy may also abstain under high estimated risk.
        if pol=='adaptive_fallback':mask=mask&np.isfinite(gate)&np.isfinite(risk)&(best_score<=gate)&~bad_quality&np.isfinite(quality)
        ix=test; pub=mask[ix]; act=y[ix]; pr=pred[ix]; b=base[ix]; po=persist[ix]; obs=np.isfinite(act);err=np.abs(pr-act)
        d=pd.DataFrame({'sensor':g.sensor.iloc[0],'lead_minutes':int(g.lead_minutes.iloc[0]),'origin':g.origin[ix].to_numpy(),'target':g.target[ix].to_numpy(),'policy':pol,'scenario':scenario,'actual':act,'forecast':np.where(pub,pr,np.nan),'published':pub,'observed':obs,'event':event[ix],'target_event':changed[ix],'baseline':b,'persistence':po,'recent_WAPE':wape[ix],'recent_MAPE':mape[ix],'recent_normalised_error':risk[ix],'risk_threshold':gate,'interval_hit':(act>=g.PI90_lower.to_numpy(float)[ix])&(act<=g.PI90_upper.to_numpy(float)[ix]),'interval_valid':np.isfinite(g.PI90_lower.to_numpy(float)[ix])&np.isfinite(g.PI90_upper.to_numpy(float)[ix]),'normalised_width':width[ix],'width_threshold':width_limit,'recent_n':n[ix],'retrain_request':request[ix],'drift_alarm':drift[ix],'quality_flag':bad_quality[ix],'selected_candidate':best_name[ix] if adaptive else BASE,'fallback_used':(~np.isfinite(b))&pub if adaptive else False,'alternate_top_candidate':(best_name[ix]!=BASE)&pub if adaptive else False})
        out.append(d)
    # Risk coverage curve on test: predeclared calibration quantiles, same base forecasts.
    curve=[]
    for q in [.1,.2,.4,.6,.8,.9,1.0]:
        z=risk[cal&np.isfinite(risk)];th=np.quantile(z,q) if len(z)>=min_count else np.nan;ix=test&np.isfinite(y); m=ix&common&(risk<=th);curve.append((q,int(ix.sum()),int(m.sum()),float(np.abs(base[m]-y[m]).sum()),float(np.abs(y[m]).sum())))
    return pd.concat(out,ignore_index=True),curve

def summarize(d,event_end):
    rows=[]
    for policy,g in d.groupby('policy',sort=False):
        obs=g.observed.to_numpy(bool);pub=g.published.to_numpy(bool);actual=g.actual.to_numpy(float);pred=g.forecast.to_numpy(float);base=g.baseline.to_numpy(float);persist=g.persistence.to_numpy(float);ae=np.abs(actual-pred)
        scenario=g.scenario.iloc[0];sensor=g.sensor.iloc[0];lead=int(g.lead_minutes.iloc[0]);event=g.event.to_numpy(bool);post=(g.origin>=event_end).to_numpy() if scenario!='clean' else np.zeros(len(g),bool)
        for phase,mask in [('all',np.ones(len(g),bool)),('event',event),('post_event',post)]:
            ok=mask&obs&pub;bm=ok&np.isfinite(base);rm=ok&np.isfinite(persist);e=ae[ok];den=np.abs(actual[ok]).sum();iv=ok&g.interval_valid.to_numpy(bool) if policy not in ['adaptive_fallback','adaptive_reweight_all'] else np.zeros(len(g),bool)
            rows.append(dict(scenario=scenario,policy=policy,sensor=sensor,lead_minutes=lead,phase=phase,opportunities=int(mask.sum()),published=int((mask&pub).sum()),observed=int((mask&obs).sum()),scored=int(ok.sum()),sum_error=e.sum(),sum_actual=den,sum_squared=(e**2).sum(),interval_n=int(iv.sum()),interval_hits=int((iv&g.interval_hit.to_numpy(bool)).sum()),MAE=e.mean() if len(e) else np.nan,WAPE=100*e.sum()/den if den>0 else np.nan,matched_base_n=int(bm.sum()),matched_base_MAE=np.abs(base[bm]-actual[bm]).mean() if bm.any() else np.nan,matched_policy_base_MAE=ae[bm].mean() if bm.any() else np.nan,matched_persistence_MAE=np.abs(persist[rm]-actual[rm]).mean() if rm.any() else np.nan,matched_policy_persistence_MAE=ae[rm].mean() if rm.any() else np.nan,retrain_requests=int((mask&g.retrain_request.to_numpy(bool)).sum()),drift_alarms=int((mask&g.drift_alarm.to_numpy(bool)).sum()),fallback_count=int((mask&g.fallback_used.to_numpy(bool)).sum())))
    return pd.DataFrame(rows)

def recovery(d,event_end):
    rows=[]
    for (scenario,policy,sensor,lead),g in d.groupby(['scenario','policy','sensor','lead_minutes'],sort=False):
        if scenario=='clean':continue
        after=g[(g.origin>=event_end)&g.published];first=after.origin.min();event_start=g.loc[g.event,'origin'].min();alarm=g.loc[(g.origin>=event_start)&g.drift_alarm,'origin'].min() if pd.notna(event_start) else pd.NaT;rows.append(dict(scenario=scenario,policy=policy,sensor=sensor,lead_minutes=lead,first_publication=first,recovery_minutes=(first-event_end).total_seconds()/60 if pd.notna(first) else np.nan,censored=pd.isna(first),first_alarm_after_fault=alarm,alarm_delay_from_first_eligible_fault_origin_minutes=(alarm-event_start).total_seconds()/60 if pd.notna(alarm) else np.nan,alarm_already_active_before_event=bool(g.loc[g.origin<event_start,'drift_alarm'].iloc[-1]) if pd.notna(event_start) and (g.origin<event_start).any() else False))
    return pd.DataFrame(rows)

def scalability(out,repeats=5):
    # Synthetic component benchmark: one update, no model inference, database or network I/O.
    rng=np.random.default_rng(42);rows=[]
    for streams in [10,50,133,500,1000]:
        for rep in range(repeats):
            pred=rng.uniform(1,100,(streams,3,7));scores=rng.uniform(.01,1,pred.shape);limit=rng.uniform(.4,.8,(streams,3));quality=rng.uniform(0,6,(streams,3));t=time.perf_counter();cpu=time.process_time()
            best=scores.min(axis=-1);weights=np.exp(-5*(scores-best[:,:,None])/np.maximum(best[:,:,None],.01));f=(weights*pred).sum(-1)/weights.sum(-1);pub=(best<=limit)&(quality<5);payload=json.dumps(np.where(pub,f,-1).tolist());wall=time.perf_counter()-t;cpu=time.process_time()-cpu
            rows.append(dict(streams=streams,leads=3,candidates=7,repeat=rep,wall_ms=wall*1000,cpu_ms=cpu*1000,forecast_decisions_per_second=streams*3/max(wall,1e-9),payload_bytes=len(payload.encode()),process_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    pd.DataFrame(rows).to_csv(out/'scalability_component.csv',index=False)

def policy_pairs(s,out):
    rows=[];rng=np.random.default_rng(42)
    for (v,h,pol),g in s[(s.scenario=='clean')&(s.phase=='all')].groupby(['variable','lead_minutes','policy']):
        for ref,col in [('ensemble','matched_base_MAE'),('persistence','matched_persistence_MAE')]:
            candidate='matched_policy_base_MAE' if ref=='ensemble' else 'matched_policy_persistence_MAE'
            x=g[[col,candidate]].dropna();d=(x[candidate]-x[col]).to_numpy();n=len(d);ci=np.quantile(d[rng.integers(0,n,(2000,n))].mean(1),[.025,.975]) if n>=2 else [np.nan,np.nan]
            rows.append(dict(variable=v,lead_minutes=h,policy=pol,reference=ref,n_sensors=n,delta_MAE=d.mean() if n else np.nan,CI95_low=ci[0],CI95_high=ci[1],comparison='identical accepted targets; does not estimate effect of abstention'))
    pd.DataFrame(rows).to_csv(out/'policy_paired_comparisons.csv',index=False)

def ablations(src,out):
    m=src.csv('matched_summary.csv');m=m[(m.split=='test')&m.lead_minutes.isin(LEADS)];pairs=src.csv('paired_comparisons.csv');pairs=pairs[(pairs.split=='test')&pairs.lead_minutes.isin(LEADS)];m.to_csv(out/'forecast_model_comparison.csv',index=False);pairs.to_csv(out/'original_paired_comparisons.csv',index=False)
    comparisons=[('cross_pollutant','Global_univariate','Global_multivariate'),('spatial','Global_multivariate','Global_spatial_quality'),('quality','Global_without_quality','Global_spatial_quality'),('weather','Global_residual','Global_weather'),('ensemble','Global_weather',BASE)]
    sensor=src.csv('sensor_summary.csv'); sensor=sensor[(sensor.split=='test')&sensor.lead_minutes.isin(LEADS)];rows=[];rng=np.random.default_rng(42)
    for name,ref,model in comparisons:
        for (v,h),g in sensor.groupby(['variable','lead_minutes']):
            p=g.pivot(index='sensor',columns='model',values='MAE');
            if ref not in p or model not in p:continue
            x=p[[ref,model]].dropna();d=(x[model]-x[ref]).to_numpy();n=len(d);ci=np.quantile(d[rng.integers(0,n,(2000,n))].mean(1),[.025,.975]) if n>=2 else [np.nan,np.nan];r=x[ref].mean();a=x[model].mean();rows.append(dict(variable=v,lead_minutes=h,component=name,reference=ref,model=model,n_sensors=n,reference_MAE=r,model_MAE=a,skill_pct=100*(1-a/r) if r>0 else np.nan,delta_MAE=a-r,CI95_low=ci[0],CI95_high=ci[1]))
    pd.DataFrame(rows).to_csv(out/'ablation_comparison.csv',index=False)
    iv=src.csv('interval_coverage.csv');iv=iv[(iv.split=='test')&iv.lead_minutes.isin(LEADS)];iv.to_csv(out/'interval_sensor.csv',index=False);iv['hits']=iv.n*iv.coverage90;iv['total_width']=iv.n*iv.mean_width;z=iv.groupby(['variable','lead_minutes']).agg(n=('n','sum'),hits=('hits','sum'),total_width=('total_width','sum'),sensor_mean_coverage=('coverage90','mean')).reset_index();z['pooled_coverage']=z.hits/z.n;z['pooled_mean_width']=z.total_width/z.n;z.to_csv(out/'interval_summary.csv',index=False)

def figures(out,summary,curves):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    def save(fig,name):fig.tight_layout();fig.savefig(out/(name+'.pdf'));fig.savefig(out/(name+'.png'),dpi=200);plt.close(fig)
    z=summary[(summary.scenario=='clean')&(summary.phase=='all')];vs=list(z.variable.unique());fig,axs=plt.subplots((len(vs)+2)//3,3,figsize=(12,3.6*((len(vs)+2)//3)),squeeze=False)
    for ax,v in zip(axs.flat,vs):
        for h,d in curves[curves.variable==v].groupby('lead_minutes'):
            ax.plot(d.coverage_pct,d.pooled_WAPE,marker='o',label=f'{h//60} h')
        ax.set(title=v,xlabel='Coverage of observed eligible targets (%)',ylabel='Pooled WAPE (%)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in list(axs.flat)[len(vs):]:ax.set_visible(False)
    save(fig,'Fig_risk_coverage')
    fig,ax=plt.subplots(figsize=(10,4.5));p=z.groupby('policy').network_publication_pct.mean().reindex(POLICIES);ax.bar(p.index,p.values);ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Mean scheduled publication (%)');save(fig,'Fig_policy_availability')
    f=summary[(summary.phase=='event')&(summary.scenario!='clean')];fig,ax=plt.subplots(figsize=(10,4.5));p=f.groupby(['scenario','policy']).eligible_publication_pct.mean().unstack();p.plot.bar(ax=ax);ax.set_ylabel('Eligible publication during fault (%)');ax.legend(fontsize=7);ax.tick_params(axis='x',rotation=20);save(fig,'Fig_fault_availability')
    b=pd.read_csv(out/'scalability_component.csv');fig,ax=plt.subplots(figsize=(6,4));p=b.groupby('streams').wall_ms.agg(['median','max']);ax.plot(p.index,p['median'],marker='o',label='Median');ax.plot(p.index,p['max'],marker='s',label='Maximum');ax.set(xlabel='Simulated sensor–pollutant streams',ylabel='Policy + serialisation time (ms)');ax.legend();save(fig,'Fig_scalability_component')
    a=pd.read_csv(out/'ablation_comparison.csv');fig,ax=plt.subplots(figsize=(9,4));p=a.groupby(['component','lead_minutes']).skill_pct.mean().unstack();p.plot.bar(ax=ax);ax.axhline(0,color='black',lw=.7);ax.set_ylabel('Mean relative MAE improvement (%)');ax.tick_params(axis='x',rotation=20);save(fig,'Fig_ablation')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--out-dir',type=Path);p.add_argument('--variables',nargs='+',choices=VARS,default=VARS);p.add_argument('--smoke',action='store_true');p.add_argument('--window-hours',type=int,default=48);p.add_argument('--min-feedback',type=int,default=48);p.add_argument('--gate-quantile',type=float,default=.8);p.add_argument('--fault-hours',type=int,default=12);p.add_argument('--save-decisions',action='store_true');a=p.parse_args();
    if not 0<a.gate_quantile<=1 or min(a.window_hours,a.min_feedback,a.fault_hours)<1:p.error('Invalid policy parameters')
    out=a.out_dir or Path(tempfile.mkdtemp(prefix='software_eval_',dir=Path.cwd()));out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    src=Source(a.source);meta=src.meta;delay=int(meta['measurement_delay_minutes'])*60*10**9;start=ts(meta['splits']['test'][0])+pd.Timedelta(days=9);end=start+pd.Timedelta(hours=a.fault_hours)
    if end>=ts(meta['splits']['test'][1]):raise ValueError('Test period too short for default fault event (day 10)')
    print('Output:',out,flush=True);(out/'metadata.json').write_text(json.dumps(dict(source=str(a.source.resolve()),source_metadata=meta,source_metadata_sha256=hashlib.sha256(src.read('run_metadata.json')).hexdigest(),arguments=vars(a),fault_start=str(start),fault_end=str(end),software_version='1.0',python=platform.python_version(),platform=platform.platform(),cpu_count=os.cpu_count(),numpy=np.__version__,pandas=pd.__version__,scope='offline replay of saved eligible forecast outputs; synthetic policy faults; no live deployment or base-model retraining',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),default=str,indent=2))
    cov=src.csv('coverage.csv');cov=cov[(cov.split=='test')&cov.lead_minutes.isin(LEADS)];tot=[];rec=[];cur=[];clean_logs=[];times=[];scalability(out)
    for v in (a.variables[:1] if a.smoke else a.variables):
        t0=time.perf_counter(); print('Evaluating',v,flush=True);g=src.csv(f'predictions_{slug(v)}.csv.gz');g=g[g.lead_minutes.isin(LEADS)].copy();g['origin']=ts(g.origin);g['target']=ts(g.target)
        if g.duplicated(['sensor','origin','lead_minutes']).any() or not ((g.target-g.origin).dt.total_seconds()==g.lead_minutes*60).all():raise ValueError('Invalid forecast keys')
        if not g.split.isin(['selection','calibration','test']).all():raise ValueError('Unexpected split')
        for split in ['selection','calibration','test']:
            lo,hi=map(ts,meta['splits'][split]);z=g[g.split==split];
            if not ((z.origin>=lo)&(z.target<hi)).all():raise ValueError('Forecast split leakage')
        if a.smoke:g=g[g.sensor.isin(g.sensor.unique()[:2])]
        for (sensor,h),group in g.groupby(['sensor','lead_minutes'],sort=False):
            for scenario in SCENARIOS:
                d,curve=run_stream(group,delay,a.window_hours*4*Q,a.min_feedback,scenario,start.value,end.value,a.gate_quantile);s=summarize(d,end);s['variable']=v;tot.append(s);r=recovery(d,end);r['variable']=v;rec.append(r)
                if scenario=='clean':
                    for q,n,sc,e,y in curve:cur.append(dict(variable=v,sensor=sensor,lead_minutes=h,quantile=q,observed=n,scored=sc,sum_error=e,sum_actual=y))
                    z=d[(d.policy=='adaptive_fallback')&(d.retrain_request|d.fallback_used|d.alternate_top_candidate)];clean_logs.append(z[['sensor','lead_minutes','origin','retrain_request','fallback_used','alternate_top_candidate','published','selected_candidate','recent_normalised_error','risk_threshold','recent_n']].assign(variable=v))
                if a.save_decisions:
                    file=out/f'decisions_{slug(v)}.csv.gz';d.assign(variable=v).to_csv(file,index=False,compression='gzip',mode='a',header=not file.exists())
        times.append(dict(variable=v,elapsed_seconds=time.perf_counter()-t0,peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024));print('Completed',v,flush=True)
    s=pd.concat(tot,ignore_index=True);s.to_csv(out/'policy_sensor_summary.csv',index=False);pd.concat(rec,ignore_index=True).to_csv(out/'fault_recovery.csv',index=False);pd.concat(clean_logs,ignore_index=True).to_csv(out/'runtime_events.csv.gz',index=False,compression='gzip');pd.DataFrame(times).to_csv(out/'replay_resources.csv',index=False)
    # Join network scheduled denominators only for full clean/all period. Fault event schedule uses eligible denominators.
    if a.smoke:cov=cov.merge(s[['variable','sensor','lead_minutes']].drop_duplicates(),on=['variable','sensor','lead_minutes'])
    keys=['variable','lead_minutes','scenario','policy','phase'];z=s.groupby(keys).agg(opportunities=('opportunities','sum'),published=('published','sum'),observed=('observed','sum'),scored=('scored','sum'),sum_error=('sum_error','sum'),sum_actual=('sum_actual','sum'),sum_squared=('sum_squared','sum'),interval_n=('interval_n','sum'),interval_hits=('interval_hits','sum'),sensor_mean_MAE=('MAE','mean'),sensor_mean_WAPE=('WAPE','mean'),n_scored_sensors=('MAE','count'),matched_base_MAE=('matched_base_MAE','mean'),matched_policy_base_MAE=('matched_policy_base_MAE','mean'),matched_persistence_MAE=('matched_persistence_MAE','mean'),matched_policy_persistence_MAE=('matched_policy_persistence_MAE','mean'),retrain_requests=('retrain_requests','sum'),fallback_count=('fallback_count','sum')).reset_index();z['eligible_publication_pct']=100*z.published/z.opportunities.where(z.opportunities>0);z['observed_scoring_pct']=100*z.scored/z.observed.where(z.observed>0);z['pooled_WAPE']=100*z.sum_error/z.sum_actual.where(z.sum_actual>0);z['accepted_interval_coverage']=z.interval_hits/z.interval_n.where(z.interval_n>0);z['pooled_RMSE']=np.sqrt(z.sum_squared/z.scored.where(z.scored>0));z=z.merge(cov.groupby(['variable','lead_minutes']).scheduled.sum().reset_index(),on=['variable','lead_minutes'],how='left');z['network_publication_pct']=np.where(z.phase=='all',100*z.published/z.scheduled,np.nan);z.to_csv(out/'policy_summary.csv',index=False)
    c=pd.DataFrame(cur);c.to_csv(out/'risk_coverage_sensor.csv',index=False);c=c.groupby(['variable','lead_minutes','quantile'])[['observed','scored','sum_error','sum_actual']].sum().reset_index();c['coverage_pct']=100*c.scored/c.observed.where(c.observed>0);c['pooled_WAPE']=100*c.sum_error/c.sum_actual.where(c.sum_actual>0);c.to_csv(out/'risk_coverage.csv',index=False)
    # Original baseline reproduction from saved observed rows, no silent cohort change.
    original=src.csv('matched_summary.csv');original=original[(original.split=='test')&(original.model==BASE)&original.lead_minutes.isin(LEADS)];check=z[(z.scenario=='clean')&(z.policy=='publish_all')&(z.phase=='all')].merge(original[['variable','lead_minutes','MAE','n_predictions']],on=['variable','lead_minutes']);check['MAE_difference']=check.sensor_mean_MAE-check.MAE;check['count_difference']=check.scored-check.n_predictions;check.to_csv(out/'baseline_reproduction.csv',index=False)
    if not a.smoke and ((check.MAE_difference.abs()>1e-4).any() or (check.count_difference!=0).any() or len(check)!=len(a.variables)*3):raise ValueError('Baseline reproduction failed')
    policy_pairs(s,out);ablations(src,out);figures(out,z,c);src.close();(out/'SUCCESS.txt').write_text('Offline software evaluation completed. See metadata for scope.\n');print('Finished:',out,flush=True)
if __name__=='__main__':main()
