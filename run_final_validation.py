#!/usr/bin/env python3
"""Locked evaluation of coverage, adaptive intervals, repeated faults and actual runtime Ridge refits."""
import argparse, json, hashlib, time, tempfile, math, resource, platform
from pathlib import Path
import numpy as np
import pandas as pd
from run_software_evaluation import Source, VARS, LEADS, BASE, REF, CANDIDATES, Q, ts, slug, window_stats

BUDGETS=(.25,.50,.75,.90)
FAULTS=('ensemble_outage','telemetry_outage','all_forecasts_outage','feedback_delay','level_shift')
WINDOW=192*Q; MIN=48; CALMIN=96; REFIT_WINDOW=7*96*Q; REFIT_COOLDOWN=24*4*Q

def q90(x):
    x=np.sort(x[np.isfinite(x)]);n=len(x)
    return float(x[min(n-1,max(0,math.ceil(.9*(n+1))-1))]) if n>=CALMIN else np.nan

def quant(x,p,min_n=MIN):
    x=x[np.isfinite(x)];return float(np.quantile(x,p)) if len(x)>=min_n else np.nan

def div(x,y):return float(x/y) if y>0 else np.nan

def metrics(y,p,mask):
    z=mask&np.isfinite(y)&np.isfinite(p);e=np.abs(y[z]-p[z]);n=int(z.sum());s=float(e.sum());a=float(np.abs(y[z]).sum())
    return dict(eligible=int(mask.sum()),scored=n,sum_error=s,sum_actual=a,MAE=div(s,n),WAPE=100*div(s,a),RMSE=np.sqrt(div(float((e**2).sum()),n)))

class Stream:
    def __init__(self,g,delay):
        self.g=g.sort_values('origin').reset_index(drop=True);g=self.g
        self.o=ts(g.origin).astype('datetime64[ns, UTC]').astype('int64').to_numpy();self.t=ts(g.target).astype('datetime64[ns, UTC]').astype('int64').to_numpy();self.delay=delay
        self.av=self.t+delay;self.sel=g.split.eq('selection').to_numpy();self.cal=g.split.eq('calibration').to_numpy();self.test=g.split.eq('test').to_numpy()
        self.y=g.actual.to_numpy(float);self.sc=g.scale.to_numpy(float);self.quality=g.quality_ratio.to_numpy(float)
        self.names=[m for m in CANDIDATES if m in g];self.p=g[self.names].to_numpy(float);self.b=self.p[:,self.names.index(BASE)];self.pers=self.p[:,self.names.index(REF)]
        self.width=(g.PI90_upper-g.PI90_lower).to_numpy(float)/self.sc
        self.keys={'variable':g.variable.iloc[0],'sensor':g.sensor.iloc[0],'lead_minutes':int(g.lead_minutes.iloc[0])}
        if np.any(~np.isfinite(self.sc)) or np.any(self.sc<=0) or np.any(np.diff(self.o)<=0):raise ValueError('Invalid stream keys/scale')
        # Selection outcomes must have matured by the first calibration issue. No selection prior used in selection-period evaluation.
        cut=self.o[self.cal].min() if self.cal.any() else (self.o[self.test].min() if self.test.any() else self.o.max())
        z=self.sel&(self.av<=cut)&np.isfinite(self.y)
        self.prior=np.array([np.mean(np.abs(self.y[z&np.isfinite(p)]-p[z&np.isfinite(p)])/self.sc[z&np.isfinite(p)]) if (z&np.isfinite(p)).any() else np.nan for p in self.p.T])
        # Actual residual Ridge uses saved causal features only, not future weather or forecast errors.
        hour=(self.o//Q)%96;ang=2*np.pi*hour/96
        self.x=np.column_stack([np.ones(len(g)),self.pers/self.sc,(g.Seasonal_daily.to_numpy(float)-self.pers)/self.sc,(g.Seasonal_weekly.to_numpy(float)-self.pers)/self.sc,np.sin(ang),np.cos(ang),np.nan_to_num(self.quality,nan=0.,posinf=10.,neginf=0.)])
        self.x=np.clip(self.x,-20,20)
        self.initial=fit_ridge(self.x,(self.y-self.pers)/self.sc,z)
    def state(self,scenario='clean',start=0,end=0):
        event=self.test&(self.o>=start)&(self.o<end);changed=self.test&(self.t>=start)&(self.t<end)
        p=self.p.copy();y=self.y.copy();av=self.av.copy();valid=np.ones(len(y),bool)
        if scenario=='ensemble_outage':p[event,self.names.index(BASE)]=np.nan
        if scenario in ('telemetry_outage','all_forecasts_outage'):valid[event]=False;p[event]=np.nan
        if scenario=='feedback_delay':av[changed]+=8*Q
        if scenario=='level_shift':y[changed]*=2
        def stats(pred):return window_stats(self.o,av,y,pred,self.sc,WINDOW,MIN)
        n,w,m,r=stats(p[:,self.names.index(BASE)])
        scores=np.column_stack([stats(a)[3] for a in p.T]);prior=np.where(np.isfinite(self.prior),self.prior,np.inf)
        with np.errstate(invalid='ignore'):
            scores=np.where(np.isfinite(scores),np.where(np.isfinite(prior),.8*scores+.2*prior,scores),prior)
        scores=np.where(np.isfinite(p)&np.isfinite(scores),scores,np.inf);best=scores.min(1);delta=np.full_like(scores,np.inf);np.subtract(scores,best[:,None],out=delta,where=np.isfinite(scores)&np.isfinite(best[:,None]));weights=np.exp(-5*delta/np.maximum(np.where(np.isfinite(best),best,1.),.01)[:,None]);den=weights.sum(1);pred=np.divide((np.nan_to_num(p,nan=0)*weights).sum(1),den,out=np.full(len(y),np.nan),where=den>0)
        # Shadow forecasts in selection are not retrospectively labelled as adaptive predictions.
        pred[self.sel]=np.nan
        return dict(p=p,y=y,av=av,valid=valid,event=event,changed=changed,base=p[:,self.names.index(BASE)],adapt=pred,n=n,w=w,m=m,r=r,best=best,scores=scores)

def fit_ridge(x,y,mask):
    mask=mask&np.isfinite(y)&np.isfinite(x).all(1)
    if mask.sum()<CALMIN:return None
    a=x[mask];b=y[mask];lo,hi=np.quantile(b,[.005,.995]);b=np.clip(b,lo,hi);pen=np.eye(a.shape[1])*30.;pen[0,0]=1e-6
    beta=np.linalg.solve(a.T@a+pen,a.T@b)
    return (beta,float(lo),float(hi))

def ridge_pred(x,base,scale,model):
    if model is None:return np.asarray(base,dtype=float).copy()
    beta,lo,hi=model;return np.maximum(0,base+scale*np.clip(x@beta,lo,hi))

def refit_replay(s,d,trigger,enable=True):
    """Actually fit coefficients on matured labels; never train on current/future targets."""
    model=s.initial;pred=ridge_pred(s.x,s.pers,s.sc,model);frozen=pred.copy();pred[s.sel]=np.nan;events=[];last=-10**30
    # use same frozen initial estimator during calibration, then enable runtime refits on test only.
    observed=np.isfinite(d['y'])&d['valid'];res=(d['y']-s.pers)/s.sc
    idx=np.flatnonzero(s.test);order=np.argsort(d['av']);av=d['av'][order]
    # Check every 4 hours at most, to prevent repeated fitting from a single alarm.
    last_check=-10**30
    for i in idx:
        o=int(s.o[i])
        if enable and o-last_check>=16*Q:
            last_check=o;upper=np.searchsorted(av,o,side='right');lower=np.searchsorted(av,o-REFIT_WINDOW,side='right');j=order[lower:upper];j=j[observed[j]]
            recent=j[d['av'][j]>o-WINDOW];past_err=np.abs(d['y'][recent]-pred[recent])/s.sc[recent];risk=float(np.mean(past_err[np.isfinite(past_err)])) if np.isfinite(past_err).sum()>=MIN else np.nan
            if np.isfinite(risk) and np.isfinite(trigger) and risk>trigger and o-last>=REFIT_COOLDOWN:
                # Recent 24h feedback is a chronological promotion holdout. It is not used for candidate fitting.
                tr=j[d['av'][j]<=o-96*Q];va=j[d['av'][j]>o-96*Q];mask=np.zeros(len(pred),bool);mask[tr]=True;start=time.perf_counter();new=fit_ridge(s.x,res,mask);elapsed=time.perf_counter()-start;last=o
                row=dict(**s.keys,origin=pd.Timestamp(o,tz='UTC'),training_n=len(tr),holdout_n=len(va),risk=risk,threshold=trigger,fit_ms=elapsed*1000,status='insufficient_feedback')
                if new is not None and len(va)>=MIN:
                    row['latest_training_target_available']=pd.Timestamp(int(d['av'][tr].max()),tz='UTC');row['latest_holdout_target_available']=pd.Timestamp(int(d['av'][va].max()),tz='UTC');row['first_holdout_target_available']=pd.Timestamp(int(d['av'][va].min()),tz='UTC')
                    oldloss=float(np.mean(np.abs(d['y'][va]-ridge_pred(s.x[va],s.pers[va],s.sc[va],model))/s.sc[va]));newloss=float(np.mean(np.abs(d['y'][va]-ridge_pred(s.x[va],s.pers[va],s.sc[va],new))/s.sc[va]));row.update(incumbent_holdout_loss=oldloss,candidate_holdout_loss=newloss,coefficient_l2_change=float(np.linalg.norm(new[0]-(model[0] if model else np.zeros_like(new[0])))),status='rejected')
                    if oldloss>0 and newloss<=.98*oldloss:model=new;row['status']='promoted'
                events.append(row)
        pred[i]=ridge_pred(s.x[i:i+1],s.pers[i:i+1],s.sc[i:i+1],model)[0] if d['valid'][i] else np.nan
    frozen[~d['valid']]=np.nan
    return frozen,pred,events

def blend_with_ridge(s,d,ridge):
    """Include refittable predictor in actual runtime ensemble; scores use issued shadow predictions."""
    ridge=ridge.copy();ridge[s.sel]=np.nan;ridge[~d['valid']]=np.nan
    rr=window_stats(s.o,d['av'],d['y'],ridge,s.sc,WINDOW,MIN)[3];prior=s.prior[s.names.index(BASE)]
    rr=np.where(np.isfinite(rr),.8*rr+.2*prior,prior) if np.isfinite(prior) else rr
    rr=np.where(np.isfinite(rr)&np.isfinite(ridge),rr,np.inf);scores=np.column_stack([d['scores'],rr]);p=np.column_stack([d['p'],ridge]);best=scores.min(1);delta=np.full_like(scores,np.inf);np.subtract(scores,best[:,None],out=delta,where=np.isfinite(scores)&np.isfinite(best[:,None]));w=np.exp(-5*delta/np.maximum(np.where(np.isfinite(best),best,1.),.01)[:,None]);den=w.sum(1);result=np.divide((np.nan_to_num(p,nan=0)*w).sum(1),den,out=np.full(len(ridge),np.nan),where=den>0);result[s.sel]=np.nan
    return result

def intervals(s,d):
    """Frozen October calibration plus optional causal rolling 7-day recalibration."""
    p=d['adapt'];err=np.abs(d['y']-p)/s.sc;cut=s.o[s.test].min() if s.test.any() else s.o.max();cal=s.cal&(d['av']<=cut);radius=q90(err[cal]);r=np.full(len(p),radius);rolling=r.copy();last=-10**30;current=radius
    order=np.argsort(d['av']);av=d['av'][order]
    for i in np.flatnonzero(s.test):
        o=int(s.o[i])
        if o-last>=16*Q:
            last=o;lo=np.searchsorted(av,o-REFIT_WINDOW,side='right');hi=np.searchsorted(av,o,side='right');j=order[lo:hi];j=j[~s.sel[j]];q=q90(err[j]);current=q if np.isfinite(q) else radius
        rolling[i]=current
    return radius,r,rolling

def interval_row(s,y,p,r,mask,method):
    radius=r*s.sc;lo=np.maximum(0,p-radius);hi=p+radius;z=mask&np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi);n=int(z.sum());hits=int(((y>=lo)&(y<=hi)&z).sum());width=hi[z]-lo[z];iscore=width+20*np.maximum(lo[z]-y[z],0)+20*np.maximum(y[z]-hi[z],0)
    return dict(**s.keys,method=method,n=n,hits=hits,coverage=div(hits,n),sum_width=float(width.sum()),mean_width=div(float(width.sum()),n),sum_interval_score=float(iscore.sum()),mean_interval_score=div(float(iscore.sum()),n))

def risks(s,d,rad):
    # Fixed relative errors rank the same base prediction. Adaptive/fallback risk ranks its own forecast.
    r=d['r'];limit=quant(r[s.cal],.8);width_limit=quant(s.width[s.cal],.8)
    norm=lambda a,b:a/max(b,1e-8) if np.isfinite(b) else np.full(len(a),np.nan)
    risk={'MAPE':d['m'],'WAPE':d['w'],'adaptive_gate':r,'uncertainty_gate':np.maximum.reduce([norm(r,limit),norm(s.width,width_limit),s.quality/5]),'adaptive_fallback':np.maximum(norm(d['best'],limit),s.quality/5)}
    preds={k:d['adapt'] if k=='adaptive_fallback' else d['base'] for k in risk}
    return risk,preds

def budgets(s,d,rad):
    risk,preds=risks(s,d,rad);common=np.isfinite(np.column_stack(list(risk.values()))).all(1)&np.isfinite(np.column_stack(list(preds.values()))).all(1)&d['valid'];test=common&s.test;cut=s.o[s.test].min() if s.test.any() else s.o.max();cal=common&s.cal&(d['av']<=cut);rows=[]
    for budget in BUDGETS:
        k=int(np.floor(budget*test.sum()))
        for name,score in risk.items():
            # Exact equal-budget retrospective ranking (never uses outcomes to rank).
            idx=np.flatnonzero(test);rank=idx[np.argsort(score[idx],kind='stable')];take=np.zeros(len(test),bool);take[rank[:k]]=True
            # Deployable threshold: learned exclusively on October calibration common support.
            th=quant(score[cal],budget);pros=test&(score<=th)
            for kind,mask in [('exact_retrospective',take),('frozen_calibration_threshold',pros)]:
                rows.append(dict(**s.keys,method=name,comparison=kind,target_coverage=budget,threshold=th if kind.startswith('frozen') else np.nan,common_eligible=int(test.sum()),common_observed=int((test&np.isfinite(d['y'])).sum()),all_eligible=int(s.test.sum()),calibration_n=int(cal.sum()),published=int(mask.sum()),coverage=div(mask.sum(),test.sum()),**metrics(d['y'],preds[name],mask)))
    return rows

def fault_rows(s,d,clean,rad,start,end,scenario,case):
    # Thresholds calibrated on clean October. For repeated faults use unchanged frozen adaptive radius.
    gate=quant(clean['r'][s.cal],.8);width_limit=quant(s.width[s.cal],.8);quality=np.isfinite(s.quality)&(s.quality<5)
    plans={'publish_all':(d['base'],d['valid']&np.isfinite(d['base'])),'fixed_MAPE20':(d['base'],d['valid']&(d['m']<=20)),'fixed_WAPE20':(d['base'],d['valid']&(d['w']<=20)),'adaptive_gate':(d['base'],d['valid']&(d['r']<=gate)),'uncertainty_gate':(d['base'],d['valid']&(d['r']<=gate)&(s.width<=width_limit)&quality),'adaptive_reweight_all':(d['adapt'],d['valid']),'adaptive_fallback':(d['adapt'],d['valid']&(d['best']<=gate)&np.isfinite(d['r'])&quality)}
    rows=[];alarm=np.isfinite(d['r'])&(d['r']>1.5*gate);clean_alarm=np.isfinite(clean['r'])&(clean['r']>1.5*gate);entry=alarm&~np.r_[False,alarm[:-1]];pre=s.test&(s.o<start)&(s.o>=start-24*4*Q);event=s.test&(s.o>=start)&(s.o<end);post=s.test&(s.o>=end)&(s.o<end+24*4*Q)
    for name,(p,mask) in plans.items():
        pub=mask&np.isfinite(p);after=np.flatnonzero(post&pub);first_alarm=np.flatnonzero((event|post)&entry);recovery=(s.o[after[0]]-end)/Q*15 if len(after) else np.nan
        for phase,subset in [('pre24h',pre),('event',event),('post24h',post)]:
            z=subset&pub;row=dict(**s.keys,case=case,scenario=scenario,start=pd.Timestamp(start,tz='UTC'),duration_hours=(end-start)/Q/4,policy=name,phase=phase,opportunities=int(subset.sum()),published=int(z.sum()),coverage=div(z.sum(),subset.sum()),recovery_minutes=recovery,alarm_entry_count=int((subset&entry).sum()),alarm_fraction=div((subset&alarm).sum(),subset.sum()),clean_alarm_fraction=div((subset&clean_alarm).sum(),subset.sum()),first_alarm_entry_minutes=(s.o[first_alarm[0]]-start)/Q*15 if len(first_alarm) else np.nan,**metrics(d['y'],p,z))
            if name in ('adaptive_reweight_all','adaptive_fallback'):
                q=interval_row(s,d['y'],p,np.full(len(p),rad),z,'adaptive_frozen');row.update(interval_n=q['n'],interval_hits=q['hits'])
            rows.append(row)
    return rows

def aggregate(df,keys):
    sums=[c for c in ['common_eligible','common_observed','all_eligible','published','opportunities','eligible','scored','sum_error','sum_actual','n','hits','sum_width','sum_interval_score','interval_n','interval_hits'] if c in df]
    z=df.groupby(keys,dropna=False)[sums].sum(min_count=1).reset_index()
    if 'scored' in z:z['pooled_MAE']=z.sum_error/z.scored.replace(0,np.nan);z['pooled_WAPE']=100*z.sum_error/z.sum_actual.replace(0,np.nan)
    if 'MAE' in df:z=z.merge(df.groupby(keys,dropna=False).MAE.mean().rename('sensor_mean_MAE').reset_index(),on=keys)
    if 'published' in z:
        denom='common_eligible' if 'common_eligible' in z else 'opportunities';z['publication_coverage']=z.published/z[denom].replace(0,np.nan)
    if 'hits' in z:z['interval_coverage']=z.hits/z.n.replace(0,np.nan);z['mean_width']=z.sum_width/z.n.replace(0,np.nan);z['mean_interval_score']=z.sum_interval_score/z.n.replace(0,np.nan)
    if 'interval_hits' in z:z['adaptive_interval_coverage']=z.interval_hits/z.interval_n.replace(0,np.nan)
    return z

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--out-dir',type=Path);p.add_argument('--variables',nargs='+',choices=VARS,default=VARS);p.add_argument('--smoke',action='store_true');p.add_argument('--skip-faults',action='store_true');p.add_argument('--fault-durations',nargs='+',type=int,default=[2,12,24]);p.add_argument('--fault-days',nargs='+',type=int,default=[4,10,20]);p.add_argument('--skip-latency',action='store_true');a=p.parse_args()
    if min(a.fault_days+a.fault_durations)<1:raise ValueError('Positive fault schedule required')
    out=a.out_dir or Path(tempfile.mkdtemp(prefix='research_final_',dir=Path.cwd()));out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output must be empty')
    src=Source(a.source);meta=src.meta;delay=int(meta['measurement_delay_minutes'])*60*10**9;lo,hi=map(ts,meta['splits']['test']);schedule=[(int((lo+pd.Timedelta(days=day-1)).value),int((lo+pd.Timedelta(days=day-1,hours=h)).value),f'd{day}_h{h}') for day in a.fault_days for h in a.fault_durations];schedule=[z for z in schedule if z[1]+96*Q<=hi.value];
    if not schedule and not a.skip_faults:raise ValueError('No fault windows fit test period')
    if a.smoke:schedule=schedule[:1]
    print('Output:',out,flush=True);print('Source:',a.source,flush=True)
    (out/'metadata.json').write_text(json.dumps(dict(source=str(a.source.resolve()),source_meta=meta,source_sha256=hashlib.sha256(src.read('run_metadata.json')).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),args=vars(a),fault_schedule=schedule,python=platform.python_version(),scope='saved forecast replay; actual residual Ridge refits; local latency prototype, not production; exact coverage retrospective and calibration thresholds prospective',budgets=BUDGETS,window_hours=48,refit_window_days=7,refit_cooldown_hours=24,interval_nominal=.9),default=str,indent=2))
    all_b=[];all_i=[];all_f=[];fault_aggregates=[];all_r=[];all_events=[];checks=[];latency=[];det=[];recoveries=[]
    variables=a.variables[:1] if a.smoke else a.variables
    for v in variables:
        print('Evaluating',v,flush=True);t0=time.perf_counter();g=src.csv(f'predictions_{slug(v)}.csv.gz');g=g[g.lead_minutes.isin(LEADS)].copy();g['origin']=ts(g.origin);g['target']=ts(g.target)
        if g.duplicated(['sensor','origin','lead_minutes']).any() or not ((g.target-g.origin).dt.total_seconds()==g.lead_minutes*60).all():raise ValueError('Invalid forecast keys')
        for split in ('selection','calibration','test'):
            l,h=map(ts,meta['splits'][split]);z=g[g.split==split];assert ((z.origin>=l)&(z.target<h)).all(), 'split leakage'
        if a.smoke:g=g[g.sensor.isin(g.sensor.unique()[:2])]
        for (sensor,h),group in g.groupby(['sensor','lead_minutes'],sort=False):
            s=Stream(group,delay)
            if not s.test.any():continue
            d=s.state();rad,fr,ro=intervals(s,d);all_b.extend(budgets(s,d,rad));checks.append(dict(**s.keys,**metrics(s.y,s.b,s.test)))
            # Original interval coverage from actual saved boundaries, not a reconstruction of clipped widths.
            lower=s.g.PI90_lower.to_numpy(float);upper=s.g.PI90_upper.to_numpy(float);z=s.test&np.isfinite(s.y)&np.isfinite(lower)&np.isfinite(upper);n=int(z.sum());hits=int((z&(s.y>=lower)&(s.y<=upper)).sum());w=upper[z]-lower[z];isc=w+20*np.maximum(lower[z]-s.y[z],0)+20*np.maximum(s.y[z]-upper[z],0);all_i.append(dict(**s.keys,method='original_ensemble',n=n,hits=hits,coverage=div(hits,n),sum_width=float(w.sum()),mean_width=div(w.sum(),n),sum_interval_score=float(isc.sum()),mean_interval_score=div(isc.sum(),n)))
            for name,r in [('adaptive_frozen',fr),('adaptive_rolling',ro)]:all_i.append(interval_row(s,s.y,d['adapt'],r,s.test,name))
            gate=quant(d['r'][s.cal],.8);fallback=s.test&(d['best']<=gate)&np.isfinite(d['r'])&np.isfinite(s.quality)&(s.quality<5)
            all_i.append(interval_row(s,s.y,d['adapt'],ro,fallback,'adaptive_fallback_rolling'))
            frozen=ridge_pred(s.x,s.pers,s.sc,s.initial);frozen[s.sel]=np.nan;_,_,_,rr=window_stats(s.o,s.av,s.y,frozen,s.sc,WINDOW,MIN);trigger=1.5*quant(rr[s.cal],.8)
            # Clean and one fixed level-shift case for actual refits; repeated five-fault policy study is separate.
            refcases=[('clean',d,0,0)];
            if schedule and not a.skip_faults:
                st,en,case=next((z for z in schedule if z[2]=='d10_h12'),schedule[0]);refcases.append(('level_shift',s.state('level_shift',st,en),st,en))
            for scenario,rd,st,en in refcases:
                f,r,events=refit_replay(s,rd,trigger);all_events.extend([dict(e,scenario=scenario) for e in events]);phases={'all':s.test}
                if scenario!='clean':phases.update(pre24h=s.test&(s.o>=st-96*Q)&(s.o<st),event=s.test&(s.o>=st)&(s.o<en),post24h=s.test&(s.o>=en)&(s.o<en+96*Q),post72h=s.test&(s.o>=en)&(s.o<en+288*Q))
                bf=blend_with_ridge(s,rd,f);br=blend_with_ridge(s,rd,r);models=[('frozen_runtime_Ridge',f),('refitted_runtime_Ridge',r),('original_ensemble',rd['base']),('adaptive_without_runtime_Ridge',rd['adapt']),('adaptive_with_frozen_Ridge',bf),('adaptive_with_refitted_Ridge',br)]
                common=np.isfinite(np.column_stack([pr for _,pr in models])).all(1)&np.isfinite(rd['y'])
                for phase,mask in phases.items():
                    for name,pr in models:all_r.append(dict(**s.keys,scenario=scenario,phase=phase,model=name,initial_fit=s.initial is not None,**metrics(rd['y'],pr,mask&common)))
                if scenario=='clean':
                    # Independently calibrate intervals for the actual refitted candidate blend (calibration uses frozen Ridge).
                    nd=dict(rd,adapt=br);_,fixed,rolling=intervals(s,nd)
                    all_i.append(interval_row(s,s.y,br,fixed,s.test,'refitted_blend_frozen_interval'))
                    all_i.append(interval_row(s,s.y,br,rolling,s.test,'refitted_blend_rolling_interval'))
                else:
                    # First sustained 4h below a model-specific pre-test calibrated risk threshold; censor absent recovery.
                    for name,pr in models:
                        z=pr.copy();z[s.sel]=np.nan;rr=window_stats(s.o,rd['av'],rd['y'],z,s.sc,WINDOW,MIN)[3];threshold=quant(rr[s.cal],.8)*1.5;good=s.test&(s.o>=en)&np.isfinite(rr)&(rr<=threshold);ix=np.flatnonzero(good);first=np.nan
                        for k in ix:
                            j=np.searchsorted(s.o,s.o[k]+16*Q,side='left')
                            if j<len(s.o) and s.o[j]-s.o[k]==16*Q and j-k==16 and good[k:j+1].all():first=(s.o[j]-en)/Q*15;break
                        recoveries.append(dict(**s.keys,scenario=scenario,model=name,threshold=threshold,recovery_minutes=first,censored=not np.isfinite(first),fault_start=pd.Timestamp(st,tz='UTC'),fault_end=pd.Timestamp(en,tz='UTC')))

            if not a.skip_faults:
                for st,en,case in schedule:
                    for scenario in FAULTS:all_f.extend(fault_rows(s,s.state(scenario,st,en),d,rad,st,en,scenario,case))
            if s.initial is not None:
                # Real, finite archived issue-time features + saved forecasts, no test outcomes sent to latency service.
                ix=np.flatnonzero(s.test&np.isfinite(d['adapt'])&np.isfinite(s.quality));
                if len(ix):
                    i=ix[0];latency.append(dict(**s.keys,x=s.x[i].tolist(),base=float(s.pers[i]),scale=float(s.sc[i]),beta=s.initial[0].tolist(),lo=s.initial[1],hi=s.initial[2],candidates=[float(z) if np.isfinite(z) else None for z in s.p[i]],prior=[float(z) if np.isfinite(z) else None for z in s.prior],quality=float(s.quality[i]),risk_limit=float(gate) if np.isfinite(gate) else None))
        print('Completed',v,'seconds',round(time.perf_counter()-t0,2),flush=True)
        if all_f:
            f=pd.DataFrame(all_f);fp=out/'repeated_fault_sensor.csv';f.to_csv(fp,index=False,mode='a',header=not fp.exists());fault_aggregates.append(aggregate(f,['variable','lead_minutes','case','scenario','policy','phase']));dp=out/'drift_alarm_comparison.csv';f[f.policy=='publish_all'][['variable','sensor','lead_minutes','case','scenario','phase','alarm_entry_count','alarm_fraction','clean_alarm_fraction','first_alarm_entry_minutes']].to_csv(dp,index=False,mode='a',header=not dp.exists());all_f.clear();del f
        # Write incrementally by pollutant for recoverable inspection; SUCCESS only after all checks.
        for name,rows in [('coverage_sensor',all_b),('adaptive_interval_sensor',all_i),('retraining_sensor',all_r),('retraining_events',all_events),('baseline_sensor',checks),('retraining_recovery',recoveries)]:
            if rows:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    b=pd.DataFrame(all_b);iv=pd.DataFrame(all_i);r=pd.DataFrame(all_r);c=pd.DataFrame(checks)
    bc=aggregate(b,['variable','lead_minutes','comparison','target_coverage','method']);cov=src.csv('coverage.csv');cov=cov[(cov.split=='test')&cov.variable.isin(variables)&cov.lead_minutes.isin(LEADS)]
    if a.smoke:cov=cov.merge(c[['variable','sensor','lead_minutes']].drop_duplicates(),on=['variable','sensor','lead_minutes'])
    bc=bc.merge(cov.groupby(['variable','lead_minutes']).scheduled.sum().reset_index(),on=['variable','lead_minutes'],how='left');bc['scheduled_publication_coverage']=bc.published/bc.scheduled.replace(0,np.nan);bc['common_support_fraction']=bc.common_eligible/bc.all_eligible.replace(0,np.nan);bc['observed_scoring_coverage']=bc.scored/bc.common_observed.replace(0,np.nan);bc.to_csv(out/'coverage_matched.csv',index=False)
    # Paired sensor bootstrap of accepted-subset risk at exactly equal eligible publication budgets.
    rng=np.random.default_rng(42);pairs=[]
    for (v,h,budget),z in b[b.comparison=='exact_retrospective'].groupby(['variable','lead_minutes','target_coverage']):
        w=z.pivot(index='sensor',columns='method',values='MAE')
        for m in [x for x in w.columns if x!='WAPE']:
            d=(w[m]-w['WAPE']).dropna().to_numpy();n=len(d);ci=np.quantile(d[rng.integers(0,n,(2000,n))].mean(1),[.025,.975]) if n>=2 else (np.nan,np.nan);pairs.append(dict(variable=v,lead_minutes=h,target_coverage=budget,method=m,reference='WAPE',n_sensors=n,delta_sensor_mean_MAE=d.mean() if n else np.nan,CI95_low=ci[0],CI95_high=ci[1],scope='equal eligible budget; accepted observations may differ; unadjusted sensor bootstrap'))
    pd.DataFrame(pairs).to_csv(out/'coverage_paired_comparisons.csv',index=False)
    aggregate(iv,['variable','lead_minutes','method']).to_csv(out/'adaptive_interval_summary.csv',index=False);aggregate(r,['variable','lead_minutes','scenario','phase','model']).to_csv(out/'retraining_summary.csv',index=False)
    if fault_aggregates:pd.concat(fault_aggregates,ignore_index=True).to_csv(out/'repeated_fault_summary.csv',index=False)
    ref=src.csv('matched_summary.csv');ref=ref[(ref.split=='test')&(ref.model==BASE)&ref.variable.isin(variables)&ref.lead_minutes.isin(LEADS)];check=c.groupby(['variable','lead_minutes']).agg(reproduced_MAE=('MAE','mean'),reproduced_n=('scored','sum')).reset_index().merge(ref[['variable','lead_minutes','MAE','n_predictions']],on=['variable','lead_minutes']);check['MAE_difference']=check.reproduced_MAE-check.MAE;check['count_difference']=check.reproduced_n-check.n_predictions;check.to_csv(out/'baseline_reproduction.csv',index=False)
    if not a.smoke and (len(check)!=len(variables)*3 or (check.count_difference!=0).any() or (check.MAE_difference.abs()>1e-4).any()):raise ValueError('Baseline reproduction failed')
    if latency and not a.skip_latency:
        from latency_service import benchmark
        benchmark(latency,out,smoke=a.smoke)
    from plot_validation import figures
    figures(out);src.close();(out/'SUCCESS.txt').write_text('Completed offline final validation. See metadata and README for scope.\n');print('Finished:',out,flush=True)

if __name__=='__main__':main()
