import unittest
import numpy as np
import pandas as pd
from run_software_evaluation import run_stream, window_stats, Q, BASE, REF

class ReplayTests(unittest.TestCase):
    def fixture(self):
        t=pd.date_range('2026-10-16',periods=96*12,freq='15min',tz='UTC');n=len(t);x=10+np.sin(np.arange(n)/15)
        return pd.DataFrame(dict(sensor='S1',lead_minutes=60,origin=t,target=t+pd.Timedelta(hours=1),split=np.where(np.arange(n)<96*4,'selection',np.where(np.arange(n)<96*8,'calibration','test')),actual=x,scale=10.,quality_ratio=1.,Persistence=x+.8,Validation_ensemble=x+.4,Global_weather=x+.5,CNN_LSTM=x+.7,TCN=x+.9,PI90_lower=x-1,PI90_upper=x+1))
    def run_case(self,g,scenario='clean'):
        start=g.origin.iloc[96*9].value;end=start+12*4*Q;return run_stream(g,Q,48*4*Q,48,scenario,start,end)[0]
    def test_mature_feedback(self):
        o=np.array([0,1,2,3,4]);avail=np.array([3,4,5,6,7]);a=np.ones(5);p=np.zeros(5);n,*_=window_stats(o,avail,a,p,a,100,1);np.testing.assert_array_equal(n,[0,0,0,1,2])
    def test_no_future_leakage(self):
        g=self.fixture();cut=g.origin.iloc[96*10];a=self.run_case(g);g.loc[g.target>=cut,'actual']*=100;b=self.run_case(g);cols=['policy','origin','forecast','published'];pd.testing.assert_frame_equal(a[a.origin<cut][cols].reset_index(drop=True),b[b.origin<cut][cols].reset_index(drop=True))
    def test_model_outage_fallback(self):
        z=self.run_case(self.fixture(),'ensemble_outage');self.assertFalse(z[(z.event)&(z.policy=='publish_all')].published.any());self.assertTrue(z[(z.event)&(z.policy=='adaptive_reweight_all')].fallback_used.any())
    def test_safe_suppression(self):
        for case in ['telemetry_outage','all_forecasts_outage']:
            z=self.run_case(self.fixture(),case);self.assertFalse(z[z.event].published.any())
    def test_registered_model_optional(self):
        g=self.fixture().drop(columns=['TCN']);z=self.run_case(g);self.assertTrue(z[z.policy=='adaptive_reweight_all'].published.any())
if __name__=='__main__':unittest.main(verbosity=2)
