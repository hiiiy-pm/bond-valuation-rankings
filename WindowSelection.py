"""Paired, exploratory diagnostics using date summaries only.
The benchmark averages over EVERY subset of the stated size within a date.
Its expectation is available analytically. No random treatment is assumed.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from price_model import read,save
from DailyStats import simulate
from DailySource import SUP,BASE

def days(src):
    a=read(src/'WeightsDay.csv').query("spec=='all'")
    b=read(src/'ByDate.csv').query("spec=='all'")
    k=['panel','u','n']
    z=a.merge(b[k+['gh','old','new','shift','lost']],on=k,validate='1:1')
    assert len(a)==len(b)==len(z)
    # gh averages G(H) over the entire date. priced already uses H outside
    # the eligible full-session pool, so gh - priced sums eligible gains
    # relative to Y, divided by n, including zeros for all other issues.
    z['eligible']=z.n-z.priced_fail
    z['added']=z.pre_fail-z.priced_fail
    assert (z.added>=0).all() and (z.added<=z.eligible).all()
    z['choice']=(z.added>0)&(z.added<z.eligible)
    z['clock']=z.gn-z.priced
    z['expected']=(z.gh-z.priced)*z.added/z.eligible.clip(lower=1)
    z['sorting']=z.clock-z.expected
    z['uniform_gain']=z.priced+z.expected
    z['volume_gap']=z.volume_change-z.change
    z['screen_pass']=z.gj-z.g0
    z['screen_total']=z.ga-z.gn
    z['screen_new']=z['new']
    np.testing.assert_allclose(z.loc[~z.choice,'sorting'],0.,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(z['shift'],z.change,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(z.clock+z.priced,z.gn,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(z.screen_pass+z.screen_new,z.screen_total,rtol=0.,atol=1.e-7)
    return z.sort_values(['panel','u'])

def run(out,src):
    z=days(src)
    rows=[]
    keys=['priced','gn','clock','expected','sorting','uniform_gain','volume_gap','screen_pass','screen_total','screen_new']
    for label,g in z.groupby('panel'):
        for block in [5,10,20]:
            for row in simulate(g,block,keys):
                rows.append(dict(panel=label,block=block,n=g.n.sum(),dates=len(g),eligible=g.eligible.sum(),
                                 added=g.added.sum(),choice=g.choice.sum(),**row))
    save(pd.DataFrame(rows),out/'WindowSelection.csv')
    rows=[]
    for lbl,one,two in [('2024',BASE[0],BASE[4]),('Pooled','LTN','NTNF')]:
        g=z[z.panel==one].set_index('u')
        h=z[z.panel==two].set_index('u')
        common=g.index.intersection(h.index).sort_values()
        g=g.loc[common]
        h=h.loc[common]
        assert len(common)==(559 if lbl=='Pooled' else 239)
        pair=pd.DataFrame(index=common)
        for c in ['gj','ga','change','clock','expected','sorting','volume_change']:
            pair['bill_'+c]=g[c]
            pair['coupon_'+c]=h[c]
            pair['gap_'+c]=g[c]-h[c]
        for block in [5,10,20]:
            for row in simulate(pair,block,list(pair.columns)):
                rows.append(dict(panel=lbl,block=block,bills=g.n.sum(),coupons=h.n.sum(),dates=len(g),**row))
    save(pd.DataFrame(rows),out/'MatchedDates.csv')
    print('Verified the same-count control, screening identity and common-date contrasts.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--summaries',type=Path,default=SUP/'Summaries')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.out,args.summaries)
