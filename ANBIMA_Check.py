"""Optional validation from five user-supplied ANBIMA bulletins. No redistributable unit prices."""
import argparse,json,hashlib,gzip
from pathlib import Path
import numpy as np
import pandas as pd
from price_model import read,save
from Institutional import gain

def check(source,cases,output,ledger):
    z=read(cases)
    reports=json.loads(ledger.read_text('utf8'))
    subset=[]
    for j in reports:
        f=source/j['gz_file']
        raw=gzip.decompress(f.read_bytes()) if f.exists() else (source/j['original_name']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==j['sha256']
        for line in raw.decode('latin1').splitlines()[3:]:
            a=line.split('@')
            if a[0]!='LTN' or a[2]!='100000':continue
            assert a[1]==j['reference_day']
            u,m=[pd.to_datetime(x,format='%Y%m%d').strftime('%Y-%m-%d') for x in [a[1],a[4]]]
            subset.append(dict(u=u,m=m,pu=float(a[8].replace(',','.'))))
    a=z[z.issue_type=='LTN'].merge(pd.DataFrame(subset),on=['u','m'],validate='1:1')
    assert len(a)>0 and a.u.nunique()==5
    pu=(a.pu-a.c)*1000.
    a['mark_gain']=gain(pu,a)
    a['price_0']=abs(a.raw-pu)
    a['price_F']=abs(a.B-pu)
    a['price_J']=abs(a.fallback-pu)
    a['change']=abs(a.raw-a.fallback)>1.e-6
    a['protected']=abs(a.B-a.fallback)>1.e-6
    a['applied']=np.where(a.after,a.gf,a.mark_gain)
    a['cross_only']=np.where(a.lost,a.mark_gain,a.gj)
    result=[]
    for name,b in [('all',a),('before17',a[a.tm<1020])]:
        h=b.groupby('u')[['mark_gain','g0','gf','gj','price_0','price_F','price_J','applied','cross_only']].mean()
        h['sample']=name
        h['n']=b.groupby('u').size()
        for k in ['change','protected','after','lost']:h[k]=b.groupby('u')[k].sum()
        result.append(h.reset_index())
    save(pd.concat(result,ignore_index=True),output)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--cases',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    check(a.source,a.cases,a.output,Path(__file__).parent/'Institution'/'ANBIMA_sources.json')
