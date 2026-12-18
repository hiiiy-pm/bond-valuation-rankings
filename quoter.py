"""Computing eligible price scenarios from a prefix-only input. All levels are in units relative to c."""
from price_model import *
from levels import KEY,index
def marks(x,levels):
    g=index(x,levels)
    band=g.groupby('index0').price.agg(['min','max']).reindex(range(len(x)))
    assert np.array_equal(band['min'].notna(),x.Lcount>0)
    return ar(band['min'].fillna(0.)),ar(band['max'].fillna(0.))
def inputs(tr,x,test,market=None,simple=None,raw=None):
    assert tr.y.notna().all() and tr.u.max()<x.u.min()
    assert not set(['y','R','S','U','ret','block','fresh','volume','odd'])&set(x)
    if market is None:market=baseline(tr,x)
    if simple is None:simple=local_blend(tr,x)[0]
    lo,hi=marks(x,test)
    loc=locations(tr,x)
    if raw is None:raw=proximity(tr,x,'clock','shares')
    W=weights(tr,x,raw)
    pooled=wm(assemble(tr,x,loc,'pooled',1.,1.),W)
    old=assemble(tr,x,loc,'last',1.,1.)
    left=wm(old,W)
    v=ar(market)
    prior=v+(left-pooled)*ar(x.Lcount>0)
    r=ar(tr.R)[None,:]
    m=ar(x.Lterminal)
    transferred=m[:,None]+ar(tr.ret.fillna(0.)-tr.Lterminal)[None,:]
    feasible=np.clip(transferred,lo[:,None],hi[:,None])
    Z=old+r*(feasible-transferred)
    projected=wm(Z,W)
    empty=ar(x.Lcount)==0
    duration=np.maximum(2.,ar(x.dv)*2520./ar(x.c)-1.)
    reliability=duration/(duration+100.)
    base_market=v+(projected-pooled)*(~empty)
    base=reliability*base_market+(1.-reliability)*projected
    pi=W@ar(tr[['U','S','R']])
    H=W/np.hypot(1.,(Z-projected[:,None])/3.)**3
    density=(H@ar(tr[['U','S','R']]))/H.sum(1)[:,None]
    mu=np.column_stack([loc['U'][1],loc['S'][1],m])
    out=x[KEY+['tm','prior_date','K','c','dv','panel']].copy()
    for k in ['both_new','new_issue']:
        if k in x:out[k]=x[k]
    out['market']=market;out['simple']=simple;out['prior']=prior
    out['prelim']=base;out['projected']=projected;out['pooled']=pooled
    out['limited']=base_market;out['free']=reliability*prior+(1.-reliability)*left
    out['eligible']=(~empty).astype(int);out['strength']=reliability
    out['outside']=np.sum(W*r*((transferred>hi[:,None]+1.e-8)|(transferred<lo[:,None]-1.e-8)),axis=1)
    for i,k in enumerate('USR'):
        out['pi'+k]=pi[:,i];out['density'+k]=density[:,i];out['mu'+k]=mu[:,i]
    return out

