"""Download verified monthly archive links and recent December observations."""
import hashlib, json, re, time, zipfile, tempfile, os, fcntl
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, unquote
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
BASE='https://archive.newcastle.urbanobservatory.ac.uk/'
API='https://newcastle.urbanobservatory.ac.uk/api/v1.1/sensors/data/csv/'
PRIMARY=['PM1','PM2.5','PM10','CO']
ALL=PRIMARY+['NO','NO2','NOx','O3','PM 4','Particle Count']
def key(s): return re.sub(r'[^a-z0-9]','',s.lower())
def slug(s): return s.replace(' ','_')
class Links(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':
            href=dict(attrs).get('href')
            if href:self.links.append(href)
def session():
    s=requests.Session(); s.headers['User-Agent']='AeroDash research archive downloader/1.0'
    s.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=2,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'])))
    return s
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def fetch(s,url,p,params=None,refresh=False):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and not refresh: return 'cached'
    fd, name = tempfile.mkstemp(prefix=p.name+'.', suffix='.part', dir=p.parent)
    os.close(fd)
    tmp=Path(name)
    try:
        with s.get(url,params=params,stream=True,timeout=(30,300)) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for b in r.iter_content(1024*1024): f.write(b)
        if p.suffix=='.zip':
            with zipfile.ZipFile(tmp) as z:
                if not any(n.lower().endswith('.csv') for n in z.namelist()): raise ValueError('ZIP contains no CSV')
                if z.testzip(): raise ValueError('Corrupt ZIP')
        else:
            with tmp.open('rb') as f: header=f.readline().decode('utf-8-sig',errors='replace')
            if ',' not in header or '<html' in header.lower() or header.lstrip().startswith(('{','[','<')):
                raise ValueError('Response is not a CSV; use the official Last 35 Days archive and save 2026-12_recent_raw.zip or .csv')
        tmp.replace(p); time.sleep(.25); return 'downloaded'
    finally:
        tmp.unlink(missing_ok=True)
def download(root,variables,months,cutoff,offline=False,refresh_recent=False,include_december=True):
    # Serialize access to the shared download cache, including manual/cache checks.
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    with (root/'.download.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another AeroDash process is downloading into this cache. Do not start a second download.')
        return _download(root,variables,months,cutoff,offline,refresh_recent,include_december)

def _download(root,variables,months,cutoff,offline=False,refresh_recent=False,include_december=True):
    root=Path(root); root.mkdir(parents=True,exist_ok=True); s=session(); rows=[]
    def record(v,m,p,status,url='',error=''):
        rows.append(dict(variable=v,month=m,path=str(p),status=status,url=url,sha256=sha(p) if p.is_file() else '',bytes=p.stat().st_size if p.is_file() else 0,error=error))
    for y,m in months:
        month=f'{y}-{m:02d}'; page=urljoin(BASE,f'agg/900/months/{y}-{m}')
        found={}; need=[v for v in variables if not (root/slug(v)/f'{month}.zip').exists() and not (root/slug(v)/f'{month}.csv').exists()]
        if need and not offline:
            try:
                r=s.get(page,timeout=(30,90)); r.raise_for_status(); parser=Links(); parser.feed(r.text)
                for href in parser.links:
                    name=unquote(href.split('/')[-1].split('?')[0]); match=re.match(r'^\d{4}-\d{1,2}-(.+)-900\.csv\.zip$',name,re.I)
                    if match: found[key(match.group(1))]=urljoin(page,href)
                if not found: raise ValueError('No monthly ZIP links parsed; archive layout may have changed')
            except Exception as e:
                for v in variables:
                    p=root/slug(v)/f'{month}.zip'; manual=p.with_suffix('.csv')
                    if manual.exists(): record(v,month,manual,'manual')
                    elif p.exists(): record(v,month,p,'cached')
                    else: record(v,month,p,'page_error',page,str(e))
                continue
        for v in variables:
            p=root/slug(v)/f'{month}.zip'; manual=p.with_suffix('.csv')
            if manual.exists(): record(v,month,manual,'manual'); continue
            if p.exists(): record(v,month,p,'cached'); continue
            url=found.get(key(v))
            if offline or not url: record(v,month,p,'missing_offline' if offline else 'not_listed',page); continue
            try: record(v,month,p,fetch(s,url,p),url); print('Downloaded',month,v,flush=True)
            except Exception as e: record(v,month,p,'download_error',url,str(e))
    if not include_december:
        return pd.DataFrame(rows)
    # December: prefer manually downloaded monthly aggregate; otherwise raw API recent data.
    month='2026-12'; page=urljoin(BASE,'agg/900/months/2026-12')
    for v in variables:
        folder=root/slug(v); agg=folder/'2026-12.zip'; manual=folder/'2026-12.csv'; raw=folder/'2026-12_recent_raw.csv'; rawzip=folder/'2026-12_recent_raw.zip'
        if manual.exists() or agg.exists(): record(v,month,manual if manual.exists() else agg,'manual_or_cached'); continue
        if rawzip.exists():
            try:
                with zipfile.ZipFile(rawzip) as z:
                    if not any(n.lower().endswith('.csv') for n in z.namelist()) or z.testzip():
                        raise ValueError('Recent raw ZIP is corrupt or contains no CSV')
                record(v,month,rawzip,'manual_recent_raw_zip',urljoin(BASE,'recent/'))
            except Exception as e: record(v,month,rawzip,'recent_error',urljoin(BASE,'recent/'),str(e))
            continue
        if offline:
            record(v,month,raw,'cached' if raw.exists() else 'missing_offline'); continue
        try:
            if not raw.exists() or refresh_recent:
                r=s.get(page,timeout=(30,60))
                if r.ok:
                    parser=Links();parser.feed(r.text)
                    for href in parser.links:
                        name=unquote(href.split('/')[-1].split('?')[0]);match=re.match(r'^2026-12-(.+)-900\.csv\.zip$',name,re.I)
                        if match and key(match.group(1))==key(v):
                            url=urljoin(page,href); record(v,month,agg,fetch(s,url,agg),url);break
            if agg.exists(): continue
            if raw.exists() and not refresh_recent: record(v,month,raw,'cached',API);continue
            # This endpoint is used by the existing AeroDash data collection scripts.
            # Request last 35 days only if the December test period is still within that range.
            now=pd.Timestamp.now(tz='UTC'); start=pd.Timestamp('2026-12-01',tz='UTC')
            if now-start>pd.Timedelta(days=35): raise RuntimeError('December no longer fully within recent API window; place monthly ZIP/CSV in cache')
            params={'last_n_days':35,'data_variable':v}
            status=fetch(s,API,raw,params,refresh_recent);record(v,month,raw,status,API+'?'+requests.compat.urlencode(params))
        except Exception as e: record(v,month,raw,'recent_error',API,str(e))
    df=pd.DataFrame(rows);return df
