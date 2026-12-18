"""Fixed-forecast sensitivity, measured in tradable units. No latent duplication labels."""
from price_model import *
from episodes import split,labels,weighted
from itertools import permutations
from hashlib import sha256
TOL=1.e-8
def side(x):
    return (x>TOL)*1.-(x< -TOL)*1.
def consistency(y,z):return (np.asarray(side(y))*side(z)>0)*1.
def circle(z,q,r,v,sg):
    # Exact mean under uniform circular starts in large-unit volume.
    # Totals of all later trades are offset by the deleted interval.
    b=q>1000
    Q=float(q[r].sum());V=float(q[b].sum())
    if Q==V:return consistency(weighted(z[~r],q[~r])-v,sg)
    k=q[b].astype(float);x=z[b]-v
    w=np.r_[0.,k.cumsum()]
    ww=np.r_[0.,(k*x).cumsum()]
    pts=np.unique(np.r_[w,(w-Q)%V])
    def at(a):
        return (a>=V)*ww[-1]+np.interp(a%V,w,ww)
    y=(q@(z-v)-at(pts+Q)+at(pts))*side(sg)
    a=y[:-1];b=y[1:]
    t=np.divide(-a,b-a,out=np.zeros_like(a),where=a!=b).clip(0.,1.)
    pos=np.where(a==b,(a>0)*1.,np.where(b>a,1.-t,t))
    if side(sg)==0:return 0.
    return float(pos@np.diff(pts)/V)
def matched(t,z,q,r,v,sg,seed,clock=False):
    unit=q.copy() if not clock else q*100+t//3600
    ids=np.where(q>1000)[0]
    rng=np.random.default_rng(seed)
    tot=np.full(1999,q@(z-v),float)
    support=0
    movable=0.
    for a in np.unique(unit[r]):
        ij=ids[unit[ids]==a]
        n=int(r[ij].sum())
        val=q[ij]*(z[ij]-v)
        if n==len(ij) or np.ptp(val)==0:
            tot-=val[r[ij]].sum()
        else:
            support=1;movable+=q[ij[0]]*min(n,len(ij)-n)
            perm=np.argpartition(rng.random((len(tot),len(ij))),n-1,axis=1)[:,:n]
            tot-=val[perm].sum(1)
    return consistency(tot/q[~r].sum(),sg).mean(),support,movable/q[r].sum()
def threshold(q,z,r,v,j):
    # Smallest divisible volume of returning large prints to erase the ranking.
    m=(v+j)*.5;d=z-m;g=q@d;f=side(g/q.sum());sg=side(j-v)
    end=side(weighted(d[~r],q[~r]))
    ans=dict(valid=int(sg!=0 and f!=0),flip=int(sg!=0 and f*end<0),start=f*sg,finish=end*sg,
             exposed=0,minimum=np.nan,fraction=np.nan,relative=np.nan,retain=np.nan)
    if not ans['valid']:return ans
    inc=r&(d*f>0);a=(d*f)[inc];b=q[inc]
    if a@b<=abs(g)+TOL*q[~r].sum():return ans
    order=np.argsort(-a);p=a[order];lot=b[order];cum=(p*lot).cumsum();i=np.searchsorted(cum,abs(g))
    w=lot[:i].sum()+(abs(g)-(cum[i-1] if i else 0.))/p[i]
    assert w<=q[r].sum()+1.e-5
    ans.update(exposed=1,minimum=w,fraction=w/q[r].sum(),relative=w/q.sum())
    if ans['flip']:ans['retain']=1.-g/(q[r]@d[r])
    return ans
def evaluate(row,book):
    a,(t,q,k,z,r,typ)=labels(row,book)
    T,Q,K,Z=split(row,book,True)
    b=Q>1000
    latest=np.unique(Z[b&(T//60==(T[b].max()//60))]).mean() if b.any() else np.nan
    out=dict(**a,latest=latest,mixed=int(r.any() and (~r).any()),nlarge=(q>1000).sum(),nret=r.sum(),nrows=len(q))
    same=np.zeros(len(q),bool)
    if r.any():
        pairs=set(zip(K[b],Q[b]))
        same=np.array([(v,w) in pairs for v,w in zip(k,q)])&r
    out.update(nsame=same.sum(),nextra=(typ==1).sum(),nruns=(typ==2).sum(),nback=(typ==3).sum())
    if not out['mixed']:return out
    v=row.market;sg=latest-v
    hit=lambda y:consistency(y-v,sg)
    score=lambda sel:hit(weighted(z[sel],q[sel]))
    h=hit(a['y']);g=hit(a['clean'])
    out.update(hit=h,other=g,gap=h-g,pairs=h-score(~same),compress=h-hit(a['no_excess']),
               switch=int(side(a['y']-v)*side(a['clean']-v)<0),strong=int(typ.max()==3),
               lotvar=int((r&~same).any()),edge=int(0<a['U']<1))
    order=np.lexsort((q,k,t))
    seed=int(sha256((row.u+':'+row.m).encode()).hexdigest()[:8],16)
    a0,c0,e0=matched(t,z,q,r,v,sg,seed,False)
    a1,c1,e1=matched(t,z,q,r,v,sg,seed,True)
    circ=circle(z[order],q[order],r[order],v,sg)
    out.update(lot=a0-g,support=c0,movable=e0,hour=a1-g,supportHour=c1,moveHour=e1,circle=circ-g,
               mechanical=h-circ,case=a0,casehour=a1,circular=circ)
    subsets={};effects=np.zeros(3)
    for code0 in range(8):
        keep=~np.isin(typ,[j+1 for j in range(3) if code0&(1<<j)])
        subsets[code0]=score(keep)
    for perm in permutations([0,1,2]):
        code0=0
        for j in perm:
            next0=code0|(1<<j)
            effects[j]+=(subsets[code0]-subsets[next0])/6.
            code0=next0
    assert abs(effects.sum()-h+g)<1.e-10
    for i in range(3):out['eff'+str(i+1)]=effects[i];out['only'+str(i+1)]=h-subsets[1<<i]
    for name,j in [('signal',2*latest-v),('quote',row.complex),('plain',row.simple),('old',row.incumbent)]:
        if not np.isfinite(j):continue
        a3=threshold(q,z,r,v,j)
        assert a3['exposed']>=a3['flip']
        out.update({name+'_'+n:f for n,f in a3.items()})
    return out
def analyze(x,bank):
    return pd.DataFrame([evaluate(row,bank) for row in x.itertuples(index=False)])

