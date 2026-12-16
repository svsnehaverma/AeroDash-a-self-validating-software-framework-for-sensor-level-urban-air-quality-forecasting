import unittest
import numpy as np
import pandas as pd
from run_final_validation import Stream, intervals, budgets, refit_replay, ridge_pred, blend_with_ridge, Q, BASE, REF, CANDIDATES, WINDOW, MIN


def example():
    n=96*22;o=pd.date_range('2026-10-16',periods=n,freq='15min',tz='UTC');t=o+pd.Timedelta(hours=2);i=np.arange(n);y=20+4*np.sin(i/12)+.2*np.cos(i/5);b=20+4*np.sin((i-8)/12);x=pd.DataFrame(dict(variable='O3',sensor='S1',lead_minutes=120,origin=o,target=t,split=np.where(i<96*8,'selection',np.where(i<96*16,'calibration','test')),actual=y,Persistence=b,Seasonal_daily=b,Seasonal_weekly=b,scale=20.,quality_ratio=1.,PI90_lower=b-8,PI90_upper=b+8));
    for j,m in enumerate(CANDIDATES):
        if m!=REF:x[m]=b+.1*j
    return x

class TestFinal(unittest.TestCase):
    def test_future_perturbation(self):
        g=example();s=Stream(g,Q);d=s.state();_,f,r=intervals(s,d);g.loc[g.index>=2000,'actual']*=100;ss=Stream(g,Q);dd=ss.state();_,ff,rr=intervals(ss,dd)
        np.testing.assert_allclose(d['adapt'][:2000],dd['adapt'][:2000],equal_nan=True);np.testing.assert_allclose(r[:2000],rr[:2000],equal_nan=True)
        _,p,_=refit_replay(s,d,.005);_,pp,_=refit_replay(ss,dd,.005);np.testing.assert_allclose(p[:2000],pp[:2000],equal_nan=True)
    def test_exact_budget(self):
        s=Stream(example(),Q);d=s.state();z=pd.DataFrame(budgets(s,d,1));z=z[z.comparison=='exact_retrospective'];self.assertEqual(z.groupby('target_coverage').published.nunique().max(),1);self.assertTrue((z.published==np.floor(z.common_eligible*z.target_coverage)).all())
    def test_outage(self):
        s=Stream(example(),Q);o=s.o[np.flatnonzero(s.test)[20]];end=o+16*Q;d=s.state('ensemble_outage',o,end);self.assertTrue(np.isnan(d['base'][d['event']]).all());self.assertTrue(np.isfinite(d['adapt'][d['event']]).all());d=s.state('all_forecasts_outage',o,end);self.assertTrue(np.isnan(d['adapt'][d['event']]).all());d=s.state('telemetry_outage',o,end);self.assertTrue(np.isnan(d['adapt'][d['event']]).all())
    def test_delayed_feedback(self):
        s=Stream(example(),Q);o=s.o[np.flatnonzero(s.test)[20]];d=s.state('feedback_delay',o,o+16*Q);self.assertTrue(((d['av']-s.av)[d['changed']]==8*Q).all())
    def test_training_guard(self):
        s=Stream(example(),Q);d=s.state();f,p,e=refit_replay(s,d,.005);self.assertGreater(len(e),0);f=pd.DataFrame(e);prom=f[f.status=='promoted'];self.assertTrue((pd.to_datetime(prom.latest_training_target_available)<pd.to_datetime(prom.first_holdout_target_available)).all());self.assertTrue((pd.to_datetime(prom.latest_holdout_target_available)<=pd.to_datetime(prom.origin)).all());self.assertTrue((prom.candidate_holdout_loss<=.98*prom.incumbent_holdout_loss).all());b=blend_with_ridge(s,d,p);self.assertTrue(np.isfinite(b[s.test]).all())
if __name__=='__main__':unittest.main(verbosity=2)
