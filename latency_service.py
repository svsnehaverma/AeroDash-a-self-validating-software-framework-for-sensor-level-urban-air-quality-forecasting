"""Local HTTP, JSON ingestion, real Ridge inference, forecast weighting, SQLite commit/read."""
import json,time,threading,sqlite3,resource,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
import pandas as pd

def benchmark(records,out,smoke=False):
    db=out/'latency_prototype.sqlite';db.unlink(missing_ok=True)
    with sqlite3.connect(db) as c:c.execute('CREATE TABLE forecast (cycle TEXT, stream INTEGER, payload TEXT, PRIMARY KEY(cycle,stream))')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send_json(self,obj):
            raw=json.dumps(obj,allow_nan=False).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_POST(self):
            t=time.perf_counter();d=json.loads(self.rfile.read(int(self.headers['Content-Length'])));rows=d['rows'];cycle=d['cycle'];ingest=time.perf_counter();x=np.asarray([r['x'] for r in rows]);beta=np.asarray([r['beta'] for r in rows]);base=np.asarray([r['base'] for r in rows]);scale=np.asarray([r['scale'] for r in rows]);pr=np.maximum(0,base+scale*np.clip((x*beta).sum(1),[r['lo'] for r in rows],[r['hi'] for r in rows]));infer=time.perf_counter();payload=[]
            for i,r in enumerate(rows):
                p=np.asarray(r['candidates'],float);s=np.asarray([np.inf if j is None else j for j in r['prior']]);good=np.isfinite(p)&np.isfinite(s)
                if good.any():
                    best=float(s[good].min());w=np.exp(-5*(s[good]-best)/max(best,.01));adaptive=float(np.dot(p[good],w)/w.sum());publish=r['risk_limit'] is not None and best<=r['risk_limit'] and r['quality']<5
                else:adaptive=None;publish=False
                payload.append({'stream':i,'ridge':float(pr[i]),'adaptive':adaptive if publish else None,'published':bool(publish)})
            policy=time.perf_counter()
            with sqlite3.connect(db) as c:c.executemany('INSERT INTO forecast VALUES (?,?,?)',[(cycle,i,json.dumps(v,allow_nan=False)) for i,v in enumerate(payload)])
            commit=time.perf_counter();self.send_json({'n':len(payload),'ingest_ms':1000*(ingest-t),'inference_ms':1000*(infer-ingest),'policy_ms':1000*(policy-infer),'commit_ms':1000*(commit-policy)})
        def do_GET(self):
            cycle=self.path.split('/')[-1];t=time.perf_counter()
            with sqlite3.connect(db) as c:rows=c.execute('SELECT payload FROM forecast WHERE cycle=? ORDER BY stream',(cycle,)).fetchall()
            self.send_json({'rows':[json.loads(r[0]) for r in rows],'read_ms':1000*(time.perf_counter()-t)})
    groups={}
    for r in records:groups.setdefault((r['variable'],r['sensor']),[]).append(r)
    groups=[v for v in groups.values() if len(v)==3]
    if not groups:raise ValueError('No complete three-lead feature snapshots for latency test')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start();url='http://127.0.0.1:'+str(server.server_port);log=[]
    try:
        workloads=[min(len(groups),10)] if smoke else [10,50,133,500,1000]
        for n in workloads:
            rows=[r for i in range(n) for r in groups[i%len(groups)]]
            for rep in range(3 if smoke else 11):
                cycle=f'{n}_{rep}';t=time.perf_counter();data=json.dumps({'cycle':cycle,'rows':rows},allow_nan=False).encode();req=urllib.request.Request(url+'/forecast',data=data,headers={'Content-Type':'application/json'},method='POST')
                with urllib.request.urlopen(req,timeout=120) as res:ack=json.load(res)
                middle=time.perf_counter()
                with urllib.request.urlopen(url+'/forecast/'+cycle,timeout=120) as res:read=json.load(res)
                end=time.perf_counter();assert ack['n']==len(rows)==len(read['rows'])
                log.append(dict(streams=n,lead_rows=len(rows),unique_source_streams=min(len(groups),n),simulated_replication=n>len(groups),repeat=rep,warmup=rep==0,client_roundtrip_ms=(end-t)*1000,post_ms=(middle-t)*1000,get_ms=(end-middle)*1000,request_bytes=len(data),peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**ack,read_ms=read['read_ms']))
    finally:server.shutdown();server.server_close();worker.join(timeout=5)
    d=pd.DataFrame(log);d.to_csv(out/'latency_cycles.csv',index=False);z=d[~d.warmup].groupby('streams').client_roundtrip_ms.agg(median_ms='median',p95_ms=lambda x:x.quantile(.95),max_ms='max',cycles='count').reset_index();z['within_15min']=z.max_ms<900000;z.to_csv(out/'latency_summary.csv',index=False);db.unlink(missing_ok=True)
