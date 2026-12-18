"""Same-second, price-and-size bundles, continuous runs, and exact price re-entry.
All feature computations use the state at the end of the origin minute.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict
def arr(x):return np.asarray(x,float)
def books(t):
    t=t.loc[(t.ticks>0)&(t.qty>0)&t.part.eq('N')].sort_values(['u','m','second','ticks','qty'])
    return {(u,m):tuple(a[k].to_numpy(np.int64) for k in ['second','qty','ticks']) for (u,m),a in t.groupby(['u','m'],sort=False)}
EMPTY=tuple(np.array([],dtype=np.int64) for k in range(3))
def split(row,bank,prefix):
    t,q,k=bank.get((row.u,row.m),EMPTY)
    ok=t<(int(row.tm)+1)*60
    b=ok if prefix else ~ok
    return t[b],q[b],k[b],(k[b]*1.e-8-row.c)*1000./row.dv
def weighted(a,w):return float(a@w/w.sum()) if len(w) else 0.
def describe(t,q,k,z,tm,p):
    # A repeated identical tuple in one second is additional volume, not another clock reset.
    n=len(t);dt=(tm*60+59-t)/60.
    extra=np.r_[False,(np.diff(t)==0)&(np.diff(q)==0)&(np.diff(k)==0)][:n]
    samepair=np.zeros(n,bool);adj=np.zeros(n,bool);reentry=np.zeros(n,bool)
    first=np.zeros(n);life=np.zeros(n);continuous=np.zeros(n)
    start={};prior={};prices=set();pairs=set()
    lastdiff={}
    for j,v in enumerate(k):
        if v not in start:
            start[v]=t[j]
        else:
            adj[j]=t[j]>prior[v]
            reentry[j]=np.any((t[:j]>prior[v])&(t[:j]<t[j])&(k[:j]!=v))
            samepair[j]=(v,q[j]) in pairs
        first[j]=(tm*60+59-start[v])/60.
        life[j]=(t[j]-start[v])/60.
        prior[v]=t[j];pairs.add((v,q[j]));prices.add(v)
    # Treat all lots at each price-second alike in crossing and re-entry features.
    for state in (adj,reentry):
        points={(v,t0) for v,t0,yes in zip(k,t,state) if yes}
        state[:]=[(v,t0) in points for v,t0 in zip(k,t)]
    ln=np.log1p
    uniq,idx=np.unique(k,return_inverse=True)
    vol=np.bincount(idx,weights=q)
    w=np.sqrt(np.minimum(q/30000.,1.))*np.exp2(-dt/65.)
    e=w*~extra
    # Collapse within-second multiplicity. A later return after another level supplies a new price episode.
    new=(life==0)
    bases={(v,t0) for v,t0,ok in zip(k,t,new|reentry) if ok}
    run=e*np.array([(v,t0) in bases for v,t0 in zip(k,t)],bool)
    core=q.sum()
    def prop(mask):return float(q[mask].sum()/core) if core else 0.
    def mean(x):return x.mean() if n else 0.
    y0=weighted(z,e)
    stats=dict(total=ln(core),count=ln(n),levels=ln(len(uniq)),seconds=ln(len(set(t))),age=min(dt) if n else 600.,
      dispersion=weighted(abs(z-y0),e),point=y0,raw=weighted(z,w),cash=weighted(z,q),episode=weighted(z,run),
      terminal=mean(z[t==t[-1]]) if n else 0.,concentration=float(vol.max()/core) if n else 0.,
      echo=prop(extra),again=prop(adj),pair=prop(samepair),turn=prop(reentry),stack=ln(extra.sum()),lag=weighted(life,e),
      span=ln((t[-1]-t[0])/60.) if n else 0.,old=weighted(z,q*adj) if adj.any() else 0.,
      returnPx=weighted(z,e*reentry) if reentry.any() else 0.,meanage=weighted(dt,e),firstage=weighted(first,e))
    return {p+k:v for k,v in stats.items()}
def at_origin(row,bank):
    t,q,k,z=split(row,bank,True)
    res={}
    for p,flag in [('L',q>1000),('S',q<=1000)]:
        res.update(describe(t[flag],q[flag],k[flag],z[flag],row.tm,p))
    return res
def labels(row,bank):
    T,Q,K,Z=split(row,bank,True)
    t,q,k,z=split(row,bank,False)
    m=Q>1000;big=q>1000
    r=big&np.isin(k,K[m]);new=big&~r;small=~big
    def share(a):return q[a].sum()/q.sum() if len(q) else 0.
    def val(a):return weighted(z[a],q[a]) if a.any() else np.nan
    ans=dict(y=val(q>0),clean=val(~r),fresh=val(new),ret=val(r),odd=val(small),R=share(r),U=share(new),S=share(small),
          block=val(big),novel=val(~np.isin(k,K)),seconds=len(np.unique(t)),volume=q.sum())
    typ=np.zeros(len(k),np.int64)
    # Disjoint accounting relative to each old level's last pre-decision sighting.
    # No sequencing of differently priced registrations sharing a second.
    extra=np.r_[False,(np.diff(t)==0)&(np.diff(q)==0)&(np.diff(k)==0)][:len(t)]
    for v in np.unique(k[r]):
        start=T[m&(K==v)].max()
        outside=np.r_[T[m&(K!=v)&(T>start)],t[big&(k!=v)]]
        select=r&(k==v)
        typ[select]=2
        if len(outside):typ[select&(t>outside.min())]=3
    typ[r&extra]=1
    for j in [1,2,3]:
        f=typ==j
        ans['w'+str(j)]=share(f)
        ans['p'+str(j)]=val(f)
        ans['drop'+str(j)]=val(~f)
    ans['no_excess']=val(~extra)
    assert abs(ans['w1']+ans['w2']+ans['w3']-ans['R'])<1e-8
    if len(z):
        assert abs(ans['y']-sum(ans[a]*np.nan_to_num(ans[b]) for a,b in zip('RUS',['ret','fresh','odd'])))<1e-7
    return ans,(t,q,k,z,r,typ)
def panel(d,bank,mode='features'):
    return pd.DataFrame([at_origin(v,bank) if mode=='features' else labels(v,bank)[0] for v in d.itertuples(index=False)])

