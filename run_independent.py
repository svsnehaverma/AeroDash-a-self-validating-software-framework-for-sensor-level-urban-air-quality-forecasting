#!/usr/bin/env python3
"""Reproduce the locked forecasting protocol on a subsequent complete calendar month(s)."""
import argparse, json, sys, time, resource
from pathlib import Path
import pandas as pd
from run_software_evaluation import Source, ts
sys.path.insert(0,str(Path(__file__).parent/'forecasting'))
import run_15min as f

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('--test-start',required=True);p.add_argument('--test-end',required=True,help='Exclusive end, first day of a month');p.add_argument('--data-dir',type=Path,default=Path('data/archive'));p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--confirm-unseen',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--fetch-new',action='store_true',help='Fetch only completed new monthly archives, no recent raw API fallback');a=p.parse_args()
    lo,hi=ts(a.test_start),ts(a.test_end);ref=Source(a.reference);m=ref.meta;old_end=ts(m['splits']['test'][1]);cfg=m['args'];
    if cfg.get('smoke') or cfg.get('weather_csv'):raise ValueError('This wrapper requires a full archive-only reference run')
    if lo<old_end or hi<=lo or lo.day!=1 or hi.day!=1 or lo!=lo.normalize() or hi!=hi.normalize():raise ValueError('Use later complete calendar months, with exclusive end')
    if hi>pd.Timestamp.now(tz='UTC'):raise ValueError('Requested test month has not finished yet')
    if not a.confirm_unseen and not a.preflight_only:raise ValueError('Confirm that the new observations have not been used in method development: --confirm-unseen')
    if a.out_dir.exists() and any(a.out_dir.iterdir()):raise ValueError('Output directory must be empty')
    if f.sha(Path(f.__file__))!=m['script_sha256']:raise ValueError('Bundled forecasting code hash differs from the reference run')
    expected_units=json.loads(ref.read('units.json'));expected_roster=ref.csv('sensor_roster.csv');old_audit=ref.csv('data_audit.csv');old_inventory={(str(r.variable),str(r.month)):str(r.sha256) for r in old_audit.itertuples()};ref.close();archive=f.archive_path;old_cut=old_end.strftime('%Y-%m');weather=list(m['weather_variables_loaded']);variables=list(cfg['variables']);months=[(t.year,t.month) for t in pd.date_range(f.START,hi-pd.Timedelta(days=1),freq='MS')];missing=[];changed=[]
    if a.fetch_new:
        new_months=[(y,mm) for y,mm in months if f'{y}-{mm:02d}'>=old_cut]
        manifest=f.download(a.data_dir,variables+weather,new_months,hi,include_december=False)
        print(manifest[['variable','month','status']].to_string(index=False),flush=True)
    # Freeze the historical archive inventory, including which optional weather archives were absent.
    def locked_path(root,v,month):
        if month<old_cut and (v,month) not in old_inventory:return None
        return archive(root,v,month)
    for (v,month),digest in old_inventory.items():
        path=archive(a.data_dir,v,month)
        if not path:missing.append((v,month,'reference archive missing'))
        elif f.sha(path)!=digest:changed.append((v,month,'SHA256 mismatch'))
    for v in variables:
        for y,mm in months:
            month=f'{y}-{mm:02d}'
            if locked_path(a.data_dir,v,month) is None:missing.append((v,month,'required pollutant archive missing'))
    if missing or changed:
        for item in missing+changed:print(*item,sep=' | ')
        raise SystemExit('Preflight failed; no refit or partial test. Restore historical archives or add the requested new months.')
    print('Archive preflight passed. Historical archive hashes match.',flush=True)
    if a.preflight_only:return
    # Training, neural tuning, model selection and interval calibration are unchanged; gap months are context only.
    f.archive_path=locked_path;f.TEST=lo;f.END=hi;f.SPLITS={k:tuple(map(ts,b)) for k,b in m['splits'].items()};f.SPLITS['test']=(lo,hi);f.MONTHS=months;f.GRID=pd.date_range(f.START,hi,freq='15min');f.T=len(f.GRID)
    timings=[]
    def timed(name,fn):
        def wrapper(*args,**kwargs):
            t=time.perf_counter();c=time.process_time();result=fn(*args,**kwargs);timings.append({'stage':name,'variable':str(args[1]) if name=='fit_predict_score' else '', 'elapsed_seconds':time.perf_counter()-t,'cpu_seconds':time.process_time()-c,'peak_process_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024});return result
        return wrapper
    for name,label in [('load_archives','load_archives'),('make_arrays','feature_generation'),('neural','neural_fit_and_predict'),('score_variable','fit_predict_score')]:setattr(f,name,timed(label,getattr(f,name)))
    # Verify feature order, training roster and units before fitting. The original module remains byte-identical.
    load=f.load_archives; arrays=f.make_arrays
    def checked_load(args,out):
        result=load(args,out);units=json.loads((out/'units.json').read_text())
        if units!=expected_units:raise ValueError('Archive units or feature inventory differs from reference')
        rows=[]
        for v,panel in {**result[0],**result[1]}.items():
            for month in pd.date_range(lo,hi-pd.Timedelta(days=1),freq='MS'):
                end=month+pd.offsets.MonthBegin(1);z=panel[(panel.index>month)&(panel.index<=end)];valid=z.notna().any(axis=1);t=z.index[valid];rows.append(dict(variable=v,month=month.strftime('%Y-%m'),observations=int(z.notna().sum().sum()),quarters_any_sensor=int(valid.sum()),expected_quarters=int((end-month).total_seconds()/900),days_any_sensor=int((t-pd.Timedelta(minutes=15)).normalize().nunique()),first_quarter_end=str(t.min()),last_quarter_end=str(t.max())))
        audit=pd.DataFrame(rows);audit.to_csv(out/'new_month_observation_audit.csv',index=False)
        if ((audit.variable.isin(variables))&(audit.observations==0)).any():raise ValueError('A required pollutant has no usable observations in a new test month')
        return result
    def checked_arrays(*args,**kwargs):
        result=arrays(*args,**kwargs)
        if result[-1]!=m['feature_names']:raise ValueError('Feature order/schema differs from reference')
        out=args[-1];roster=pd.read_csv(out/'sensor_roster.csv').sort_values(['sensor','variable']).reset_index(drop=True);expected=expected_roster.sort_values(['sensor','variable']).reset_index(drop=True)
        pd.testing.assert_frame_equal(roster,expected,check_dtype=False)
        return result
    f.load_archives=checked_load;f.make_arrays=checked_arrays
    # Time actual LightGBM fitting and prediction batches in addition to coarse forecasting stages.
    old_lgbm=f.LGBMRegressor;model_timings=[]
    class TimedLGBM(old_lgbm):
        def fit(self,X,y,*args,**kwargs):
            t=time.perf_counter();r=super().fit(X,y,*args,**kwargs);model_timings.append(dict(stage='LightGBM_fit',rows=len(X),features=X.shape[1],elapsed_seconds=time.perf_counter()-t));return r
        def predict(self,X,*args,**kwargs):
            t=time.perf_counter();r=super().predict(X,*args,**kwargs);model_timings.append(dict(stage='LightGBM_predict',rows=len(X),features=X.shape[1],elapsed_seconds=time.perf_counter()-t));return r
    f.LGBMRegressor=TimedLGBM
    argv=['run_15min.py','--data-dir',str(a.data_dir),'--out-dir',str(a.out_dir),'--variables',*variables,'--weather-vars',*weather]
    for k in ['threads','device','trees','train_stride','tune_stride','eval_stride','max_neural_origins','max_tune_origins','batch_size','patience','delay_quarters','max_epochs']:
        argv.extend(['--'+k.replace('_','-'),str(cfg[k])])
    for k in ['no_neural','no_spatial','full_grid','quick_neural']:
        if cfg.get(k):argv.append('--'+k.replace('_','-'))
    sys.argv=argv;f.main();pmeta=a.out_dir/'run_metadata.json';new=json.loads(pmeta.read_text());new['exploratory_november_reuse']=False;new['candidate_independent_test']=True;new['independence_user_attested']=a.confirm_unseen;new['reference_metadata']=m;new['protocol_note']='Refit using the same locked historical training, tuning, selection and calibration periods; not identical saved base-model weights; new test outcomes were not used to tune. Completeness of new monthly archives must be verified from the data audit.';pmeta.write_text(json.dumps(new,indent=2));pd.DataFrame(timings).to_csv(a.out_dir/'forecast_stage_resources.csv',index=False);pd.DataFrame(model_timings).to_csv(a.out_dir/'actual_lightgbm_batch_latency.csv',index=False)
    print('Independent-protocol candidate results:',a.out_dir,flush=True)
if __name__=='__main__':main()
