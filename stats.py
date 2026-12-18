"""Date-balanced estimands and moving blocks. Intervals describe date variation conditional on fitted forecasts."""
from price_model import *
from functools import lru_cache
@lru_cache(maxsize=28)
def draws(n,k):
    rng=np.random.default_rng(1625)
    b=rng.integers(n,size=(9999,(n+k-1)//k),dtype=np.int32)
    return ((b[:,:,None]+np.arange(k,dtype=np.int32))%n).reshape(9999,-1)[:,:n]
def bs(x,v,k=10):
    ok=np.isfinite(ar(v));q=x.loc[ok];a=day(q,ar(v)[ok]).dropna()
    if not len(a):return {}
    n=len(a);y=ar(a)
    lo,hi=np.quantile(y[draws(n,k)].mean(1),[.025,.975]) if n>=2*k else (np.nan,np.nan)
    return dict(rows=len(q),days=n,bills=q.m.nunique(),block=k,mean=a.mean(),low=lo,high=hi)
def difference(x,a,b,name='y'):
    return (abs(ar(x[name]-x[a]))-abs(ar(x[name]-x[b])))*ar(x.dv)
def score(x):
    out=[]
    def log(g,s,v,label,k=10):
        row=bs(g,v,k)
        if row:out.append(dict(sample=s,metric=label,**row))
    ok=x.y.notna();keys={'all':ok,'paired':ok&(x.large==1),'mixed':x.mixed==1,'DI':x.priorDI.notna()&ok,
        'short':ok&(x.K<60),'middle':ok&x.K.between(60,750),'long':ok&(x.K>750),'recurs':ok&(x.R>0),'other':ok&(x.R==0)}
    for y in x.u.str[:4].unique():keys[y]=ok&x.u.str.startswith(y)
    if 'both_new' in x:keys['untouched']=ok&(x.both_new==1)
    if 'panel' in x and 'dec16' in x.panel.unique():keys['earlier']=ok&~x.panel.isin(['dec16','end26','end25','gap25'])
    for s,b in keys.items():
        g=x.loc[b].copy()
        if not len(g):continue
        for k in ['market','simple','complex','priorDI','incumbent','incPlus','unlinked','isolated','noClock','pure','half','pointAnchor','rawAnchor','runAnchor','estimated','volumeAnchor','signDI','signTerminal','signSimple']:
            if k in ['market','simple','complex','priorDI','incumbent','incPlus']:log(g,s,abs(g[k]-g.y)*g.dv,'loss_'+k)
            if k!='complex':log(g,s,difference(g,k,'complex'),k)
        for a,c in [('market','isolated'),('incumbent','incPlus'),('market','incPlus'),('market','unlinked'),('market','incumbent')]:
            log(g,s,difference(g,a,c),a+'_'+c)
        for t in ['clean','no_excess','novel','block']:
            log(g,s,difference(g,'market','complex',t),'target_'+t)
        if not (g.mixed==1).any():continue
        p=g[g.mixed==1]
        for field in 'gap hit other pairs compress eff1 eff2 eff3 only1 only2 only3 lot hour circle mechanical case casehour circular switch'.split():
            log(p,s,p[field]*100,'pp_'+field)
        for k in ['lot','hour']:
            r=p[p['support' if k=='lot' else 'supportHour']==1]
            if len(r):log(r,s,r[k]*100,'pp_on_'+k)
        for field in ['quote','plain','old']:
            r=p[p[field+'_valid']==1]
            if len(r):log(r,s,r[field+'_flip']*100,field+'_flips')
        if s in ['all','mixed','paired','DI','untouched']:
            for k in [5,20]:
                for a in ['market','simple','priorDI','unlinked']:
                    log(g,s,difference(g,a,'complex'),a,k)
                for a in ['gap','circle','lot']:log(p,s,100*p[a],'pp_'+a,k)
    return pd.DataFrame(out)
def omissions(d):
    rows=[]
    for metric in ['market','simple','unlinked','gap','circle','lot']:
        if metric in ['gap','circle','lot']:
            g=d[d.mixed==1].copy()
            g['diff']=100*g[metric]
        else:
            g=d[d.y.notna()&d[metric].notna()].copy()
            g['diff']=difference(g,metric,'complex')
        for label,f in [('month',g.u.str[:7]),('bill',g.m)]:
            for val in sorted(f.unique()):
                z=g[f!=val];rows.append(dict(metric=metric,drop=label,key=val,mean=day(z,z['diff']).mean()))
    return pd.DataFrame(rows)

