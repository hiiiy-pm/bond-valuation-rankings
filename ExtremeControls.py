"""Repeat the primary comparisons without extreme post-valuation observations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from Run import features,load
from episodes import panel, books
from Condition import estimate
import FRL

def exercise(out):
    records=[]
    for name in ['CouponTraining','Coupon']:
        base=load(name)
        cash=load(name+'_Cash').merge(base[['u','m','tm','c']],on=['u','m'],how='left',validate='m:1')
        drop=(cash.second//60>cash.tm)&(cash.ticks*1e-8>10*cash.c)
        assert drop.sum()==1
        records.append((base,cash.loc[~drop].copy()))
    (tr,training),(test,remaining)=records
    tb=books(training)
    design=pd.concat([features(tr,tb)[0],panel(tr,tb,'labels')],axis=1).dropna(subset=['y']).reset_index(drop=True)
    assert len(design)==1086
    re=estimate(test,books(remaining),design,features)
    assert len(re)==674
    re=re.dropna(subset=['y']).copy()
    assert len(re)==655
    untouched,tape=FRL.data('Coupon')
    a=remaining.query("part=='N' and ticks>0 and qty>0").sort_values(['second','ticks','qty'])
    filtered={key:g[['second','qty','ticks']].to_numpy(np.int64).T for key,g in a.groupby(['u','m'])}
    fixed=untouched.copy()
    for col in ('y','R'):
        m=re.set_index(FRL.KEY)[col]
        fixed[col]=[m.loc[key] for key in fixed[FRL.KEY].itertuples(index=False,name=None)]
    allrows=[]
    for label,prices,book in [('original',untouched,tape),('outcome_only',fixed,filtered),('reestimated',re,filtered)]:
        n,cases,_,frame=FRL.run('Coupon',(prices,book))
        joint,_=FRL.stress('Coupon',frame)
        for x in joint:
            x['type']=label
            x['mixed']=n
            x['reversible']=sum(c['tau']==0 for c in cases)
            x['whole50']=sum(c['tau']==0 and 2*c['best']<=c['R'] for c in cases)
            x['whole50_margin50']=sum(c['tau']==50 and 2*c['best']<=c['R'] for c in cases)
            allrows.append(x)
    result=pd.DataFrame(allrows)
    result.to_csv(out/'outlier_joint.csv',index=False)
    print(result.query("mode in ['original','half','free']").drop(columns=['deleted','at_k_minus_1','at_k']).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    exercise(p.parse_args().out)
