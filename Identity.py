"""The administrative and yield diagnostics are separate from pricing."""
from price_model import *
from episodes import books,split,weighted
from diagnoses import side,consistency
def controls(df,tape,dest):
    keys=['u','m']
    a=tape[(tape.part=='N')&(tape.qty>1000)].merge(df[keys+['K']],on=keys,validate='m:1')
    ticks=ar(a.ticks)*1.e-8
    y=ar(a.rate)*.0001
    def count(k):
        def level(rate):return 1000*np.exp(-(ar(a.K)+k)*np.log1p(rate*.01)/252.)
        return ((ticks>=level(y+.0001)-.000001)&(ticks<=level(y-.0001)+.000001)&(y>0)).sum()
    ids=keys+['second','ticks','qty']
    bundle=a.groupby(ids)
    assert bundle.rate.nunique().max()==bundle.cents.nunique().max()==1
    times=a.groupby(keys+['ticks']).second
    init=a[a.second==times.transform('min')].groupby(keys+['ticks']).qty
    record=dict(n=len(a),same=count(0),plus=count(1),minus=count(-1),groups=(bundle.size()>1).sum(),
          extra=len(a)-bundle.ngroups,first=init.ngroups,ties=(init.size()>1).sum(),different=(init.nunique()>1).sum())
    save(pd.DataFrame([record]),dest/'RateCheck.csv')
    bank=books(tape);f=tape[tape.part=='F']
    rows=[]
    for p in df[df.mixed==1].itertuples(index=False):
        T,Q,K,Z=split(p,bank,True);t,q,k,z=split(p,bank,False)
        b=Q>1000;r=(q>1000)&np.isin(k,K[b])
        pair=set(zip(K[b],Q[b]))
        same=r&np.array([(v,w) in pair for v,w in zip(k,q)])
        extra=np.r_[False,(np.diff(t)==0)&(np.diff(q)==0)&(np.diff(k)==0)]
        flags=f[(f.u==p.u)&(f.m==p.m)&(f.second<p.h*60)&(f.qty>1000)]
        exclusive=(q>1000)&~r&np.isin(k,flags.ticks)
        for name,j in [('all',r),('same',same),('different',r&~same),('excess',r&extra),('F only',exclusive)]:
            assert (~j).any()
            target=weighted(z[~j],q[~j]);mid=(p.complex+p.market)/2.
            change=side(target-mid)*side(p.y-mid)<0
            rows.append(dict(u=p.u,m=p.m,rule=name,quantity=q[j].sum(),n=j.sum(),switch=int(change),hit=consistency(target-p.market,p.latest-p.market)))
    save(pd.DataFrame(rows),dest/'Identity.csv')

