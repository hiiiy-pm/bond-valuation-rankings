"""Risk sets of quoted levels. Prices distinct at Selic precision. Same-second ties have no order."""
from price_model import *
from episodes import split
def levels(d,bank,observe=False):
    records=[]
    for row in d.itertuples(index=False):
        t,q,k,z=split(row,bank,True);b=q>1000
        t,q,k,z=t[b],q[b],k[b],z[b]
        if not len(q):continue
        vals,first,ix=np.unique(k,return_index=True,return_inverse=True)
        last=t//60==t[-1]//60
        ref=z[last];ml=np.unique(ref).mean()
        if observe:
            T,Q,K,Z=split(row,bank,False)
        for j,v in enumerate(vals):
            sel=ix==j;a=t[sel];lot=q[sel];p=z[first[j]]
            secs=np.unique(a);extra=len(a)-len(set(zip(a,lot)))
            other=t[(t>a.min())&(t<a.max())&~sel]
            age=(row.tm*60+59-a.max())/60
            rec=dict(u=row.u,h=row.h,m=row.m,tick=v,price=p,latest=ml,
                life=(max(a)-min(a))/60.,age=age,initial=(row.tm*60+59-min(a))/60.,volume=np.log1p(lot.sum()),
                largest=np.log1p(lot.max()),firstvol=np.log1p(lot[a==min(a)].sum()),endvol=np.log1p(lot[a==max(a)].sum()),
                single=int(len(a)==1),bundles=len(a)-extra,bunch=extra,core=len(set(lot)),seen=len(secs),
                through=len(np.unique(other)),rest=len(np.unique(t[t>max(a)])),share=lot.sum()/sum(q),back=int(max(a)==t[-1]),
                spread=abs(p-row.center),contract=abs(p),dist=abs(p-row.Lcash),gap=abs(p-ml),out=abs(p-row.previous),
                clock=row.tm,lifeBill=row.K,level=row.Llevels,stack=row.Lcount,scale=row.Ltotal)
            if observe:rec['truth']=Q[(Q>1000)&(K==v)].sum()/max(1,Q.sum())
            records.append(rec)
    return pd.DataFrame(records)
KEY=['u','h','m']
def index(d,a):
    right=d[KEY].copy();right['index0']=np.arange(len(d))
    return a.merge(right,on=KEY,how='inner',sort=False,validate='m:1').reset_index(drop=True)
def loclevel(tr,x,dev,test,mask='full'):
    p=index(tr,dev);r=index(x,test)
    fields=list(p.loc[:,'life':'scale'])
    if mask=='blind':fields='spread contract dist gap out clock lifeBill level stack scale'.split()
    def train(a,b):
        forest=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=25,max_features=.70,random_state=5027,n_jobs=1,max_depth=14)
        forest.fit(ar(a[fields]),np.c_[ar(a.truth),np.sqrt(ar(a.truth)),ar(a.truth)>0.])
        return np.maximum(forest.predict(ar(b[fields]))[:,0],1.e-7)
    # Out-of-fold fits keep a level from predicting its own recurrence.
    p['prob']=np.nan
    folds=pd.factorize(p.u,sort=True)[0]%4
    for j in range(4):
        p.loc[folds==j,'prob']=train(p[folds!=j],p[folds==j])
    r['prob']=train(p,r)
    def compact(d,b):
        b['omega']=b.prob/b.groupby('index0').prob.transform('sum')
        b['vw']=b.omega*b.price
        return b.groupby('index0').vw.sum().reindex(range(len(d))).fillna(0.).to_numpy()
    return (compact(tr,p),compact(x,r)),r
def level_scenarios(tr,x,loc,est,kind='point'):
    b=assemble(tr,x,loc,'last',1.,1.)
    i,j=est
    return b+ar(tr.R)[None,:]*((j-ar(x.Lterminal))[:,None]-(i-ar(tr.Lterminal))[None,:])

