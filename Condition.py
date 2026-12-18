"""Conditional price calibration. The reveal callback is called AFTER all quotes for that day exist."""
from quoter import *
from episodes import panel
def kernel(x,pi,ii,jj,clock,L,match=True):
    diff=clock[ii,None]-clock[jj]
    assert diff.min()>0
    wt=np.exp2(-diff/45.-.5*((L[ii,None]-L[jj])/.72)**2/np.log(2.))
    wt*=1.+(ar0(x.m)[ii,None]==ar0(x.m)[jj])
    if match:wt*=np.exp(-.5*((pi[ii,0,None]-pi[jj,0])**2/.23**2+(pi[ii,1,None]-pi[jj,1])**2/.18**2))
    return wt
def stepfit(X,e,w):
    d=X.shape[1]
    coef=np.zeros((len(w),d))
    offset=np.eye(d)[None,:,:]*6.
    e=np.clip(e,-120.,120.)
    outer=np.einsum('ij,ik->ijk',X,X).reshape(len(X),-1)
    for _ in range(9):
        W=w/np.hypot(1.,(e[None,:]-coef@X.T)/4.)
        mat=(W@outer).reshape(len(w),d,d)+offset
        rhs=W@(X*e[:,None])
        coef=np.linalg.solve(mat,rhs[:,:,None])[:,:,0]
    return coef
def designs(z):
    p=ar(z[['piU','piS','piR']])
    u,s,r=p.T
    mu=ar(z[['muU','muS','muR']])
    def gaps(base):return (10.*np.tanh((mu-ar(base)[:,None])/10.)/5.).T
    A,B,C=gaps(z.prelim)
    one=np.ones(len(u))
    full=np.column_stack([u,s,u*A,s*B,r*C])
    # Controls with identical window and update algorithm. No realized volume at quotation.
    base=ar(z.prelim)
    models={'complex':(full,base,True),'common':(one[:,None],base,True),
        'price':(np.column_stack([one,A,B,C*ar(z.eligible)]),base,True),
        'share':(p[:,:2],base,True),'noR':(np.column_stack([1.-s,s,(1.-s)*A,s*B]),base,True),
        'flatMarket':(one[:,None],ar(z.market),True),
        'noMatch':(full,base,False),'unweighted':(np.column_stack([one,A,B,C*ar(z.eligible)]),base,False)}
    V=ar(z.market)
    A,B,C=gaps(V)
    models['marketFull']=(np.column_stack([u,s,u*A,s*B,r*C]),V,True)
    models['marketNoR']=(np.column_stack([1.-s,s,(1.-s)*A,s*B]),V,True)
    models['marketOnly']=(one[:,None],V,False)
    return p,models
def sequence(z,reveal):
    assert len(z.u.str[:4].unique())==1 and not z.duplicated(['u','m']).any()
    assert 'y' not in z
    pi,models=designs(z)
    t=pd.to_datetime(z.u).to_numpy().astype('datetime64[D]').astype(int)
    L=np.log(np.maximum(2.,ar(z.dv)*2520./ar(z.c)-1.)+18.)
    observed=np.full(len(z),np.nan)
    pieces=[]
    for date,ii in z.groupby('u',sort=True).indices.items():
        jj=np.flatnonzero(np.isfinite(observed))
        f=z.iloc[ii].copy()
        w={k:kernel(z,pi,ii,jj,t,L,k) for k in [True,False]} if len(jj) else {}
        for key,(X,base,match) in models.items():
            beta=stepfit(X[jj],observed[jj]-base[jj],w[match]) if len(jj) else np.zeros_like(X[ii])
            parts=X[ii]*beta
            f[key]=base[ii]+parts.sum(1)
            if key=='complex':
                for j,k in enumerate(['u','s','Ugap','Sgap','Rgap']):
                    f['part_'+k]=parts[:,j]
                    f['beta_'+k]=beta[:,j]
        f['earlier']=len(jj)
        f['equalSign']=ar(f.market)+np.sign(ar(f.simple-f.market))*np.abs(ar(f.complex-f.market))
        labels=reveal(date,ii,f.copy())
        assert len(labels)==len(ii) and not set(f)&set(labels)
        observed[ii]=ar(labels.y)
        labels.index=f.index
        pieces.append(pd.concat([f,labels],axis=1))
    return pd.concat(pieces).sort_index().reset_index(drop=True)
def static(tr,x,test,legacy=None):
    kw={}
    if legacy is not None:
        assert np.array_equal(x[KEY],legacy[KEY])
        kw=dict(market=ar(legacy.market),simple=ar(legacy.simple))
    z=inputs(tr,x,test,**kw)
    if legacy is not None:
        np.testing.assert_allclose(z.prior,legacy.complex,atol=1.e-7,rtol=1.e-8)
        for col in ['incumbent','priorDI']:z[col]=ar(legacy[col])
    for flag in [0,1]:
        a=dates(tr)*ar(tr.dv)
        if flag==0:a*=ar(tr.R==0)
        z.loc[z.eligible==flag,'naiveR']=a@ar(tr.R)/a.sum()
    return z
def estimate(d,bank,tr,features,legacy=None,reveal=None):
    x,test=features(d,bank)
    z=static(tr,x,test,legacy)
    if reveal is None:reveal=lambda date,ii,f:panel(f,bank,'labels')
    return sequence(z,reveal)

