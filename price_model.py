"""Joint conditional resampling of return volumes, new large prices and smaller cash."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from types import SimpleNamespace
def ar(x):return np.asarray(x,float)
def read(f):return pd.read_csv(f,float_precision='round_trip',low_memory=False)
def save(d,f):f.parent.mkdir(exist_ok=True,parents=True);d.to_csv(f,index=False,float_format='%.17g',lineterminator='\n')
def dates(x):return 1./x.groupby('u').u.transform('size').to_numpy()
def day(x,v):return pd.Series(ar(v)).groupby(ar0(x.u)).mean()
def ar0(o):return np.asarray(o)
def wm(z,w):
    single=z.ndim==1
    if single:z=z[None,:];w=w[None,:]
    j=np.argsort(z,axis=1,kind='stable')
    i=np.arange(len(w))[:,None]
    f=np.cumsum(w[i,j],axis=1)
    assert np.min(f[:,-1])>0
    p=np.argmax(f>=f[:,[-1]]*.5,axis=1)
    a=z[i[:,0],j[i[:,0],p]]
    return a[0] if single else a
def refit_location(x,z,y,w,penalty=.012):
    w=w/w.sum()
    sc=np.maximum(.25,np.sqrt(w@((x-w@x)**2)));sc[0]=1.
    a=x/sc
    def f(b):
        e=a@b-y;l=np.hypot(.75,e)
        pp=b.copy();pp[0]=0.
        return w@l+penalty*.5*(pp@pp),a.T@(w*e/l)+penalty*pp
    fit=minimize(f,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':600})
    assert fit.success,fit.message
    b=fit.x/sc
    return x@b,z@b,b
def block_design(x,small):
    v=x.previous
    a=np.clip(x.event-x.center,-30,30)
    valid=x.batch>0
    cols=[np.ones(len(x)),v,x.center,x.quick,x.near,x.cross,x.smooth,x.hot*(x['last']-x.center),
        x.bigLast-x.center,x.ownCPrice-x.center,a*(x.batch>=np.log1p(1001)),x.bigMed-x.center,
        (x.off-v).clip(-10,10),(x.minute-840)/120,(x.tenor-350)/150]
    if small:
        cols.extend([a*((x.batch<np.log1p(1001))&valid),x.tinyPrice-x.center,
            x.tinyMed-x.center,x.otherNMed-x.center,x.tinyLast-x.center,
            x.tinyPlus-x.tinyMinus,x.tinyCount,x.pastshift20,x.pastratio20])
    return np.column_stack(cols).clip(-55.,55.)
def train_center(tr,x,k,small=False):
    X,Z=block_design(tr,small),block_design(x,small)
    price={'U':'fresh','R':'ret','S':'odd','B':'block'}[k]
    share=(1.-tr.S if k=='B' else tr[k])
    w=dates(tr)*ar(share)*ar(tr.dv)
    return refit_location(X,Z,ar(tr[price].fillna(0.)),w)[:2]
def atoms(x,clock):
    p=ar(x.Lpoint)
    # Earlier block levels form the support of a return. Preserve a price component rather than imputing innovations.
    if clock=='volume':return ar(x.Lcash)
    if clock=='raw':return ar(x.Lraw)
    if clock=='run':return ar(x.Lepisode)
    if clock=='last':return ar(x.Lterminal)
    return p
def onefeature(x,flavor='clock'):
    lead='tenor tm quickDisp quickW smoothDisp crossW near center previous hot batch total gap event current lagC hhi'.split()
    others='tinyCount tinyQty tinyPrice tinyLast tinyMed bigCount bigQty bigAge bigPrice ownCCount ownCQty ownCAge otherBPrice otherNMed otherBFlow otherBQty otherCCount'.split()
    old='pasttrade5 pastblock5 pastratio5 pastamount5 pastshift5 pasttrade20 pastblock20 pastratio20 pastamount20 pastBqty20 pastSqty20 pastshift20 pastpositive20 pastrecords20'.split()
    names=lead+others+old
    if flavor=='clock':
        names+=[p+c for p in ['L','S'] for c in 'total count levels seconds age dispersion echo again pair turn stack lag span concentration meanage firstage'.split()]
    if flavor=='minimal':names='tenor tm bigQty tinyQty bigAge pastblock20 pastratio20 pasttrade20'.split()
    return ar(x[names])
def proximity(tr,x,kind='clock',target='shares',leaf=24,seed=61327,ntree=192):
    a=onefeature(tr,kind);b=onefeature(x,kind)
    S=ar(tr.S);R=ar(tr.R);U=ar(tr.U)
    T=np.column_stack([R,S,R**.5,S**.5,U**.5])
    if target=='micro':T=S
    if target=='extreme':T=np.column_stack([R,S,R>.5,S>.5,R>0.,S==1])
    if target=='sign':T=np.column_stack([S,R,np.tanh((tr.y-tr.center)/5.)])
    tree=ExtraTreesRegressor(n_estimators=ntree,max_depth=16,min_samples_leaf=leaf,max_features=.72,random_state=seed,n_jobs=1).fit(a,T)
    def sparse(ff):
        L=tree.apply(ff);offs=np.cumsum([0]+[e.tree_.node_count for e in tree.estimators_])
        idx=L+offs[:-1][None,:]
        return csr_matrix((np.ones(idx.size),idx.ravel(),np.arange(0,idx.size+1,ntree)),shape=(len(ff),offs[-1]))
    h=sparse(a);q=sparse(b)
    mass=q@h.multiply(1./np.maximum(1.,ar(h.sum(axis=0)).ravel())).T
    return mass.toarray()/ntree
def standard(x):return .5*ar(x.center+x.previous)
def locations(tr,x):
    out={k:train_center(tr,x,k,k=='S') for k in ['U','B','S']}
    out['prior']=(standard(tr),standard(x))
    return out
def assemble(tr,x,loc,mode='point',mu=.5,sm=.5):
    # Price changes in normalized units relative to the earlier contract price.
    r=ar(tr.R);u=ar(tr.U);s=ar(tr.S)
    def centers(d,ix):
        base=loc['prior'][ix]
        if mode=='pooled':
            large=mu*loc['B'][ix]+(1.-mu)*base
            return large,large,large+sm*(loc['S'][ix]-loc['B'][ix])
        b=loc['U'][ix]
        fresh=mu*b+(1.-mu)*base
        small=fresh+sm*(loc['S'][ix]-b)
        cash=atoms(d,mode)
        if mode=='nolink':cash=fresh
        if mode=='soft':cash=(cash+fresh)*.5
        return np.where(d.Lcount>0,cash,fresh),fresh,small
    A=centers(tr,0);B=centers(x,1)
    shock=ar(tr.y)-r*A[0]-u*A[1]-s*A[2]
    return shock[None,:]+r[None,:]*B[0][:,None]+u[None,:]*B[1][:,None]+s[None,:]*B[2][:,None]
def weights(tr,x,raw,cash=1.,restrict=True):
    h=raw*dates(tr)[None,:]*(ar(tr.dv)[None,:]**cash)
    if restrict:h*=np.where((ar(x.Lcount)[:,None]==0.)&(ar(tr.R)[None,:]>0.),0.,1.)
    return h/h.sum(1,keepdims=True)
def local_blend(tr,x):
    # Transparent, non-DI cash comparison. Frozen slope using only earlier priced days.
    mask=ar(tr.Lcount)>0
    p=tr[mask]
    if p.u.nunique()<20:raise ValueError('insufficient support')
    l=ar(p.Lterminal)
    target=np.divide(ar(p.y),l,out=np.zeros_like(l),where=l!=0.)
    beta=np.clip(wm(target,dates(p)*ar(p.dv)*abs(l)),0.,1.)
    return np.where(x.Lcount>0,beta*ar(x.Lterminal),np.nan),beta


def baseline(tr,x):
    # Size regressions and six earlier-market forests with the original median absolute-loss rule.
    cols=list(tr.columns);main=cols[cols.index('quick'):cols.index('amount')+1]
    history=cols[cols.index('history'):cols.index('pastrecords20')+1]
    assert len(main)==101 and len(history)==21,(len(main),len(history))
    a=(ar(tr.y)*ar(tr.dv))/ar(tr.dv)-standard(tr);y=np.arcsinh(a/5.)
    T=np.column_stack([y,np.clip(a/10,-3.,3.),ar(tr.S)*1.5,ar(tr.S)>.5,np.log1p(ar(tr.volume))/6.,abs(y)*.5])
    pieces=[]
    for fields in [main,main+history]:
        X=ar(tr[fields]);Q=ar(x[fields])
        for leaf in [9,18,36]:
            tree=ExtraTreesRegressor(n_estimators=160,max_depth=16,min_samples_leaf=leaf,max_features=.72,random_state=6415,n_jobs=1).fit(X,T)
            off=np.cumsum([0]+[j.tree_.node_count for j in tree.estimators_])
            def make(X):
                ix=(tree.apply(X)+off[:-1]).ravel()
                return csr_matrix((np.ones(len(ix)),ix,np.arange(0,len(ix)+1,160)),shape=(len(X),off[-1]))
            h=make(X)
            raw=(make(Q)@h.multiply(1./np.maximum(1.,np.asarray(h.sum(axis=0)).ravel())).T).toarray()/160.
            pieces.append(weights(tr,x,raw,1.,False))
    m=assemble(tr,x,locations(tr,x),'pooled',.5,.5)
    return wm(m,np.mean(pieces,axis=0))

