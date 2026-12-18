"""Separate four nested shortfalls using the same observed daily price source."""
from pathlib import Path
import argparse
import numpy as np
from price_model import read,save
from DailyStats import simulate
from DailySource import SUP
import pandas as pd

def run(root,src):
    a=read(src/'WeightsDay.csv').query("spec=='all'")
    b=read(src/'ByDate.csv').query("spec=='all'")
    k=['panel','u']
    z=a.merge(b[k+['old','new','shift','lost']],on=k,validate='1:1')
    assert len(a)==len(b)==len(z)
    z['full']=z.session-z.g0
    z['records']=z.priced-z.session
    z['clock']=z.gn-z.priced
    z['net']=z.ga-z.gj
    z['n_full']=z.whole_fail
    z['n_records']=z.priced_fail-z.whole_fail
    z['n_clock']=z.pre_fail-z.priced_fail
    z['n_new']=z.all_fail-z.pre_fail
    z['n_net']=z.all_fail
    keys=['full','records','clock','new','net']
    assert z[['n_'+c for c in keys]].ge(0).all().all() and (z.n_new==z.lost).all()
    np.testing.assert_allclose(z.full+z.records+z.clock,z.old,atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(z.full+z.records+z.clock+z.new,z.net,atol=1.e-7,rtol=0.)
    out=[]
    for panel,g in z.groupby('panel'):
        g=g.sort_values('u')
        for row in simulate(g,10,keys):
            c=row['measure']
            out.append(dict(panel=panel,group=c,failures=g['n_'+c].sum(),dates=len(g),effect=row['point'],
                  lo=row['lo'],hi=row['hi'],family_lo=row['fourlo'],family_hi=row['fourhi']))
    save(pd.DataFrame(out),root/'FailureGroups.csv')
    print('Nested source contrasts verified on every date.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--summaries',type=Path,default=SUP/'Summaries')
    args=p.parse_args()
    run(args.out,args.summaries)
