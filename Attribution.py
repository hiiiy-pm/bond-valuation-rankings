"""Exploratory mechanism tests. All scores keep the original fitted forecasts."""
from price_model import *
from episodes import split
from stats import bs
from diagnoses import threshold
def eligible_scores(p,g):
    T,Q,K,Z=split(p,g,True);t,q,k,z=split(p,g,False)
    large=q>1000;old=Q>1000;r=large&np.isin(k,K[old])
    pairs=set(zip(K[old],Q[old]));same=np.array([(v,w) in pairs for v,w in zip(k,q)],bool)&r
    extra=np.r_[False,(np.diff(t)==0)&(np.diff(k)==0)&(np.diff(q)==0)]
    inter=np.zeros(len(r),bool)
    for v in np.unique(k[r]):
        time=T[old&(K==v)].max()
        times=np.r_[T[old&(T>time)&(K!=v)],t[large&(k!=v)]]
        if len(times):inter|=(k==v)&r&(t>times.min())
    for label,mask in [('copies',r&extra),('size',same),('same_uninterrupted',same&~inter),('diff_size',r&~same),('intervening',r&inter),('uninterrupted',r&~inter),('returns',r)]:
        a=threshold(q,z,mask,p.market,p.complex)
        yield dict(u=p.u,m=p.m,identity=label,n=mask.sum(),quantity=q[mask].sum(),exposed=a['exposed'],flip=a['flip'])
def explain(z,bank,tr,dest,tag):
    prob=[];cases=[]
    for y in sorted(z.u.str[:4].unique()):
        f=z[z.u.str.startswith(y)&z.y.notna()&(z.large==1)].copy()
        old=tr[(tr.u<y)&(tr.Lcount>0)&tr.y.notna()]
        mean=day(old,old.R).mean()
        f['constant']=mean
        def category(a):
            return np.where(a.K<60,0,np.where(a.K>750,2,1))*4+np.searchsorted([601,721,901],ar(a.h))
        cell=category(old);test=category(f)
        means={j:day(old[cell==j],old.R[cell==j]).mean() for j in np.unique(cell)}
        f['adjusted']=[means.get(j,mean) for j in test]
        f['risk']=f.expectR
        f['gain']=abs(f.R-mean)**2-abs(f.R-f.risk)**2
        f['conditional']=abs(f.R-f.adjusted)**2-abs(f.R-f.risk)**2
        f['benefit']=f.dv*(abs(f.y-f.market)-abs(f.y-f.complex))
        f['win']=(f.benefit>0)*1.
        f['present']=(f.R>0)*1.
        prob.append(f)
        for p in f[(f.mixed==1)&(f.quote_valid==1)].itertuples(index=False):
            cases.extend(eligible_scores(p,bank))
    p=pd.concat(prob,ignore_index=True)
    later=p[p.R>0].copy()
    from episodes import at_origin
    prices=pd.DataFrame([at_origin(row,bank) for row in later.itertuples(index=False)],index=later.index)
    later['cash']=prices.Lcash;later['weighted']=prices.Lpoint;later['multiple']=prices.Llevels>np.log(2.)+1.e-8
    lr=[]
    for s,g in [('all',later),('mixed',later[later.mixed==1]),('multiple',later[later.multiple])]:
        for c in ['market','terminal','level']:
            v=(abs(g.ret-g.market)-abs(g.ret-g[c]))*g.dv
            lr.append(dict(group=s,anchor=c,**bs(g,v)))
        for c in ['terminal','cash','weighted']:
            v=(abs(g.ret-g[c])-abs(g.ret-g.level))*g.dv
            lr.append(dict(group=s,anchor='vs_'+c,**bs(g,v)))
    save(pd.DataFrame(lr),dest/(tag+'_ReturnAnchor.csv'))
    b=p.risk.median()
    results=[]
    for s,g in [('all',p),('lower',p[p.risk<=b]),('upper',p[p.risk>b]),('long',p[p.K>750]),('short',p[p.K<60])]:
        for a in ['constant','risk','R','gain','conditional','benefit','present']:
            results.append(dict(group=s,field=a,cut=b,**bs(g,g[a])))
    save(pd.DataFrame(results),dest/(tag+'_Attribution.csv'))
    save(pd.DataFrame(cases),dest/(tag+'_IdentitySets.csv'))

