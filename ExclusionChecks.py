"""Retrospective sensitivity of valuation review. All quotes and decision times stay fixed."""
from fractions import Fraction
import numpy as np
import pandas as pd
from price_model import read, save
from episodes import books, split
from diagnoses import threshold
from WholeLots import optimum

def matched(panel, rows):
    """An issue-date counts only when all three comparisons admit a strict initial ranking."""
    stats=[]
    for flag in ('switch','whole50','whole_possible'):
        p=rows.pivot(index=['u','m'],columns='arm',values=flag)
        p=p[['prior','simple','complex']].dropna()
        count=p.sum(axis=1)
        stats.append(dict(panel=panel,test=flag,common=len(p),any=int((count>0).sum()),
                          all=int((count==3).sum()),one=int((count==1).sum()),two=int((count==2).sum()),
                          prior=int(p.prior.sum()),simple=int(p.simple.sum()),complex=int(p.complex.sum())))
    return stats

def minimum(p,amount,levels,returns):
    """Minimize whole-record quantity at the same strict boundary as in WholeLots.py."""
    f=Fraction
    center=(f(float(p.market))+f(float(p.prior)))/2
    s=1 if f(float(p.y))>center else -1
    bound=(f(float(p.c))+(center-s*f(1,10**8))*f(float(p.dv))/1000)*10**8
    coeff=[s*(int(k)*bound.denominator-bound.numerator) for k in levels]
    need=sum(int(q)*v for q,v in zip(amount,coeff))+1
    assert need>0
    items=[(v,int(q)) for q,v,r in zip(amount,coeff,returns) if r and v>0]
    return optimum(items,need)

def size_check(panel,rows,bank):
    # Both legs use the same strict cutoff. A cutoff of 999 admits exactly 1,000.
    limits=(500,999,1000,2000,5000)
    counts={k:dict(mixed=0,full=0,selective=0,divisible50=0,whole50=0) for k in limits}
    for p in rows[rows.y.notna()].itertuples(index=False):
        _,sizes,prices,_=split(p,bank,True)
        _,amount,levels,z=split(p,bank,False)
        for cut in limits:
            returns=(amount>cut)&np.isin(levels,prices[sizes>cut])
            if not returns.any() or returns.all():
                continue
            info=threshold(amount,z,returns,p.market,p.prior)
            if not info['valid']:
                continue
            c=counts[cut]
            c['mixed']+=1
            c['full']+=int(info['flip'])
            if not info['exposed']:
                continue
            c['selective']+=1
            c['divisible50']+=int(info['fraction']<.5)
            m=minimum(p,amount,levels,returns)
            assert m is not None
            c['whole50']+=int(2*m<=amount[returns].sum())
    return [dict(panel=panel,cutoff=k,**counts[k]) for k in limits]

def run(out,data):
    records=read(out/'Ranking_Cases.csv')
    matches,limits=[],[]
    for panel in ('Development','Transfer','Coupon','Edge'):
        sub=records[records.panel==panel]
        matches.extend(matched(panel,sub))
        checks=size_check(panel,read(out/(panel+'_Prices.csv')),books(read(data/(panel+'_Cash.csv'))))
        base=sub[sub.arm=='prior']
        value=next(z for z in checks if z['cutoff']==1000)
        assert [value[v] for v in ['mixed','full','selective','divisible50','whole50']]==[
            len(base),base.switch.sum(),base.whole_possible.sum(),base.divisible50.sum(),base.whole50.sum()]
        limits.extend(checks)
    save(pd.DataFrame(matches),out/'Matched_Comparisons.csv')
    save(pd.DataFrame(limits),out/'Size_Sensitivity.csv')
