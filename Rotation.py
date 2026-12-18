"""Exploratory control. Average the LOSS DIFFERENCE over exact equal-volume rotations.
No simulation of intraday prices. Bootstrap across dates only after integration.
"""
from price_model import read, save
from episodes import books
from HistoryInputs import assemble, bills, FILES
from Retention import transactions, matrix
from stats import draws
import numpy as np
import pandas as pd
from pathlib import Path

def absolute(x,z):
    # Integral of the absolute value of an affine function on a unit interval.
    a,b=x[:-1]-z,x[1:]-z
    piece=.5*(np.abs(a)+np.abs(b))
    cross=a*b<0
    piece[cross]=.5*(a[cross]**2+b[cross]**2)/(np.abs(a[cross])+np.abs(b[cross]))
    return piece

def rotation(p,book):
    v=p.market*p.dv
    f=p.prior*p.dv
    y=p.raw
    orig=abs(y-v)-abs(y-f)
    width=p.Q-p.remaining
    if p.remaining==0 or width==0:
        return [orig]*3
    t,q,k=book[p.u,p.m]
    take=(t//60>p.tm)&(q>1000)
    q=q[take];ticks=k[take]
    z=(ticks*1e-8-p.c)*1000
    edges=np.r_[0,q.cumsum()]
    L=edges[-1]
    assert L>=width>0
    # Rotate the starting position on the continuous quantity axis. Integrate
    # from the two sets of points where either endpoint changes trade.
    x=np.unique(np.r_[edges,(edges-width)%L])
    w=np.diff(x)/L
    cum=np.r_[0.,np.cumsum(q*z)]
    def value(u):
        return np.interp(u%L,edges,cum)+(u//L)*cum[-1]
    removed=value(x+width)-value(x)
    assert abs(w@(.5*(removed[1:]+removed[:-1]))-cum[-1]*width/L)<1e-6*width
    other=(p.Q*y-removed)/p.remaining
    def integrated(price):
        out=w@(absolute(price,v)-absolute(price,f))
        assert abs(out)<=abs(f-v)+1.e-6
        return out
    full=integrated(other)
    if p.hshare>=.10:
        return full,full,full
    # Return recurring or control volume proportionally, preserving floor and h.
    return full,orig,integrated((1-p.hshare/.10)*removed/width+(p.hshare/.10)*other)

def check(out,items):
    table=[]; data=[]
    for name,frame,book in items:
        z=transactions(name,frame.dropna(subset=['y']),book,1000)
        a=matrix(z)
        comp=np.asarray([rotation(p,book) for p in z.itertuples(index=False)])
        actual=np.column_stack([a['full'],*a['policy'](.10)])
        for j,label in enumerate(['filter','fallback10','partial10']):
            pairs=z[['u','m']].assign(panel=name,rule=label,actual=actual[:,j],rotation=comp[:,j])
            pairs['difference']=pairs.actual-pairs.rotation
            data.append(pairs)
            stats=pairs.groupby('u').agg(raw=('difference','mean'),count=('m','size'))
            vals=stats.raw.to_numpy();n=stats['count'].to_numpy()
            for metric in ['date','issue_day']:
                wt=a['w'] if metric=='date' else np.ones(len(z))/len(z)
                observed=wt@actual[:,j];control=wt@comp[:,j]
                for k in (5,10,20):
                    ix=draws(len(vals),k)
                    reps=vals[ix].mean(1) if metric=='date' else (vals*n)[ix].sum(1)/n[ix].sum(1)
                    lo,hi=np.quantile(reps,[.025,.975])
                    table.append(dict(panel=name,rule=label,metric=metric,block=k,actual=observed,control=control,
                                      gap=observed-control,low=lo,high=hi))
    save(pd.DataFrame(table),out/'Rotation.csv')
    save(pd.concat(data,ignore_index=True),out/'RotationCases.csv')

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    out=ap.parse_args().out
    assert np.allclose(absolute(np.array([-2.,2.,2.]),0),[1.,2.])
    items=[]
    z=read(out/'Bills24_Valuations.csv')
    book=books(bills()[1])
    for key,v in [('AllBills24',z),('Extension24',z[z.orig==1]),('Other24',z[z.orig==0])]:
        items.append((key,v,book))
    for y,panel in [(2023,'Coupons23H2'),(2024,'Coupons24')]:
        items.append((panel,read(out/(panel+'_Valuations.csv')),books(assemble(FILES/('NTNF_%s'%y))[1])))
    check(out,items)
