"""Ex post conditioning diagnostics. These outputs use later outcomes and cannot be used as live forecasts."""
from Condition import *
from stats import bs,day
from episodes import panel
def recovery(tr,d,bank,features):
    # Refit the same scenario distribution as the first stage. No new training labels.
    x,levels=features(d,bank)
    y=panel(d,bank,'labels')
    lo,hi=marks(x,levels)
    loc=locations(tr,x)
    Z=assemble(tr,x,loc,'last',1.,1.)
    W=weights(tr,x,proximity(tr,x,'clock','shares'))
    r=ar(tr.R)
    T=ar(x.Lterminal)[:,None]+ar(tr.ret.fillna(0.)-tr.Lterminal)[None,:]
    A=np.clip(T,lo[:,None],hi[:,None])
    N=np.divide(Z-r[None,:]*T,1.-r[None,:],out=np.zeros_like(Z),where=r[None,:]<1.)
    proj=wm(Z+r[None,:]*(A-T),W)
    result=[]
    for i in np.flatnonzero(y.y.notna()):
        rho=y.R.iat[i]
        mixed=(rho>0 and rho<1)
        support=((r>0)&(r<1)) if mixed else (r==rho)
        mass=W[i]*support
        fallback=mass.sum()==0
        if fallback:mass=dates(tr)*ar(tr.dv)*support
        if mixed:
            # A smooth proximity to the actual volume share only within the mixed class.
            mass*=np.exp(-.5*((r-rho)/.15)**2)
        assert mass.sum()>0
        ix=mass>0
        w=mass[ix]/mass.sum()
        a=A[i,ix]*rho
        n=N[i,ix]*(1.-rho)
        at=y.ret.iat[i]*rho if rho>0 else 0.
        nt=y.clean.iat[i]*(1.-rho) if rho<1 else 0.
        assert abs(at+nt-y.y.iat[i])<1.e-6
        rhat=wm(a,w)
        nhat=wm(n,w)
        q=wm(a+n,w)
        g=x.iloc[i]
        result.append(dict(u=g.u,h=g.h,m=g.m,dv=g.dv,K=g.K,y=y.y.iat[i],R=rho,mixed=int(mixed),
              fall=int(fallback),ess=1./(w@w),projected=proj[i],givenR=q,givenRA=at+nhat,givenRN=nt+rhat,
              adverseA=g.dv*abs(rhat-at),adverseN=g.dv*abs(nhat-nt)))
    return pd.DataFrame(result)
def summary(g,out,k):
    save(g,out/(k+'_ConditionalDraws.csv'))
    rows=[]
    for s,b in [('all',g.y.notna()),('mixed',g.mixed==1),('short',g.K<60),('long',g.K>750),('zero',g.R==0),('mixed_supported',(g.mixed==1)&(g.ess>=5))]:
        a=g[b]
        if not len(a):continue
        loss=lambda key:abs(a[key]-a.y)*a.dv
        for name,v in [('base',loss('projected')),('givenR',loss('givenR')),('givenRA',loss('givenRA')),('givenRN',loss('givenRN')),
                ('share_gain',loss('projected')-loss('givenR')),('return_price_gain',loss('givenR')-loss('givenRA')),
                ('other_price_gain',loss('givenR')-loss('givenRN')),('diff',loss('givenRA')-loss('givenRN')),
                ('ess',a.ess),('fallback',a.fall)]:
            info=bs(a,v)
            rows.append(dict(sample=s,metric=name,**info))
        np.testing.assert_allclose(loss('givenRA'),a.adverseN,atol=1e-6)
        np.testing.assert_allclose(loss('givenRN'),a.adverseA,atol=1e-6)
    save(pd.DataFrame(rows),out/(k+'_ConditionalChecks.csv'))
def feasible(g,out,k):
    # At an empty H, the feasible recurring mass is exactly zero. Keep the formal envelope as a separate sensitivity.
    a=g[g.y.notna()].copy()
    a['upper_R']=a.maxR.where(a.eligible==1,a.zeroR)
    lo=a[['zeroR','upper_R']].min(axis=1)
    hi=a[['zeroR','upper_R']].max(axis=1)
    assert ((a.unit>=lo-1.e-6)&(a.unit<=hi+1.e-6)).all()
    assert ((a.folded>=lo-1.e-6)&(a.folded<=hi+1.e-6)).all()
    a['best']=np.minimum(hi,np.maximum(lo,a.y))
    rows=[]
    for name,v in [('width',(hi-lo)*a.dv),('outside_band',abs(a.y-a.best)>1.e-8),('ceiling',(abs(a.folded-a.y)-abs(a.best-a.y))*a.dv),
                   ('empty',a.eligible==0)]:
        rows.append(dict(metric=name,**bs(a,v)))
    save(pd.DataFrame(rows),out/(k+'_Feasible.csv'))
def diagnose(load,book,features,train,out):
    warm=load('CouponTraining')
    b=book('CouponTraining')
    t=pd.concat([features(warm,b)[0],panel(warm,b,'labels')],axis=1).dropna(subset=['y']).reset_index(drop=True)
    for k in ['Transfer','Development','Coupon','Edge']:
        g=read(out/(k+'_Prices.csv'))
        if k!='Edge':
            q=read(out/(k+'_Channel.csv'))
            assert np.array_equal(g[KEY],q[KEY])
            g=g.merge(q,on=KEY,how='left',validate='one_to_one')
        feasible(g,out,k)
        d=load(k)
        if k=='Edge':d=d.merge(load('Edge_Keys')[['u','m']],on=['u','m'],how='inner',validate='one_to_one')
        bank=book(k)
        groups=[]
        for y,a in d.groupby(d.u.str[:4]):
            tr=t if k in ['Edge','Coupon'] else train[train.u<y].reset_index(drop=True)
            groups.append(recovery(tr,a.reset_index(drop=True),bank,features))
        r=pd.concat(groups,ignore_index=True)
        f=g.dropna(subset=['y'])
        assert np.array_equal(f[KEY],r[KEY])
        np.testing.assert_allclose(f.projected,r.projected,atol=1.e-7,rtol=1.e-8)
        summary(r,out,k)
        print(k,'conditioning diagnostics verified',len(r),flush=True)
