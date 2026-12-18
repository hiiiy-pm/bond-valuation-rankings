"""Post-lock sensitivity to any removal up to a per-case share of returning quantity."""
from episodes import split,weighted
from diagnoses import circle,side,matched
from price_model import *
from hashlib import sha256
GRID=np.arange(0,101,dtype=float)*.01
def limit(z,q,r,sign):
    # Maximizing sign*retained mean: smallest signed observations leave first.
    a=np.argsort(z[r]*sign,kind='stable')
    m=z[r][a]*sign;s=q[r][a].astype(float)
    t=q.sum();y=sign*(q@z)
    x=np.r_[0.,s.cumsum()];d=np.r_[0.,(s*m).cumsum()]
    budget=GRID*x[-1]
    v=np.interp(budget,x,d)
    den=t-budget
    yy=np.divide(y-v,den,where=den>0,out=np.full(len(v),m[-1]))
    # The optimum may exhaust a level before the deletion cap.
    exact=(y-d[x<t])/(t-x[x<t])
    peak=int(np.argmax(exact))
    yy[budget>=x[peak]]=exact[peak]
    assert np.min(np.diff(yy))>-1.e-6
    return sign*yy
def post(x,bank):
    subset=x[x.y.notna()].reset_index(drop=True)
    n=len(subset);l=np.empty((n,len(GRID)));h=l.copy()
    flank=[]
    for i,p in enumerate(subset.itertuples(index=False)):
        T,Q,K,Z=split(p,bank,True);t,q,k,z=split(p,bank,False)
        r=(q>1000)&np.isin(k,K[Q>1000])
        l[i,:]=h[i,:]=p.y
        if not r.any():continue
        l[i]=limit(z,q,r,-1);h[i]=limit(z,q,r,1)
        if not p.mixed or not p.quote_valid:continue
        v=(p.market+p.complex)/2.;sg=p.y-v
        seed=int(sha256((p.u+':'+p.m).encode()).hexdigest()[:8],16)
        c=1.-circle(z,q,r,v,sg)
        g,b,_=matched(t,z,q,r,v,sg,seed)
        flank.append(dict(u=p.u,m=p.m,change=p.quote_flip,circular=c,excess=p.quote_flip-c,lot_excess=p.quote_flip-(1.-g),support=b,
          threshold=p.quote_fraction,pivot=p.quote_relative,initial=p.quote_start))
    assert np.max(abs(l[:,0]-ar(subset.y)))<1.e-7
    assert np.max(abs(h[:,0]-ar(subset.y)))<1.e-7
    assert np.min(h-l)>-1.e-7
    rows=[]
    for c in ['market','simple','priorDI','unlinked']:
        ok=ar0(subset[c].notna());a=subset[ok]
        if not len(a):continue
        w=dates(a);w/=w.sum()
        q=ar(a.complex)[:,None];v=ar(a[c])[:,None]
        def delta(y):return (abs(y-v)-abs(y-q))*ar(a.dv)[:,None]
        p=delta(l[ok]);r=delta(h[ok])
        lo=w@np.minimum(p,r);hi=w@np.maximum(p,r)
        for b,u,v0 in zip(GRID,lo,hi):
            rows.append(dict(comparison=c,cap=b,lower=u,upper=v0))
    return pd.DataFrame(rows),pd.DataFrame(flank)

