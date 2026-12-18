"""Error tolerances and limits on disputed volume for two fixed quotes. All decisions retrospective."""
from price_model import np,pd,ar,read,save,day
from episodes import books,split
from WholeLots import F,optimum
from diagnoses import TOL
from stats import bs
from itertools import product
TOLERANCES=[0,1,10,25,50,100,250]
KEY=['u','h','m']
def frontier(p,bank):
    _,Q,K,_=split(p,bank,True)
    _,q,k,_=split(p,bank,False)
    r=(q>1000)&np.isin(k,K[Q>1000])
    assert r.any() and (~r).any()
    mid=(F(float(p.prior))+F(float(p.market)))/2
    d=F(float(p.dv))
    y=F(float(p.y))
    sig=1 if y>mid else -1
    size=int(q[r].sum())
    clean=int(q[~r].sum())
    out=[]
    for tol in TOLERANCES:
        # Beyond the opposite margin, retaining the numerical tolerance of the original calculations.
        possible=abs(p.loss_gap)>tol
        shift=F(tol,2)/d
        target=mid-sig*shift
        tick=(F(float(p.c))+target*d/1000)*10**8
        scores=[sig*(int(i)*tick.denominator-tick.numerator) for i in k]
        needed=sum(int(u)*v for u,v in zip(q,scores))
        assert needed>0
        take=sorted([(v,int(u)) for ok,u,v in zip(r,q,scores) if ok and v>0],reverse=True)
        frac=np.nan
        if possible and sum(v*u for v,u in take)>needed:
            rem=needed;amount=0
            for score,lots in take:
                if lots*score>=rem:
                    frac=(amount+float(F(rem,score)))/size
                    break
                amount+=lots;rem-=score*lots
        bound=(F(float(p.c))+(target-sig*F(1,10**8))*d/1000)*10**8
        val=[sig*(int(i)*bound.denominator-bound.numerator) for i in k]
        goal=sum(int(u)*v for u,v in zip(q,val))+1
        use=[(v,int(u)) for ok,u,v in zip(r,q,val) if ok and v>0]
        full=int(possible and sum(v*int(u) for v,u,ok in zip(val,q,r) if ok)>=goal)
        assert full==int(p.switch and abs(p.loss_gap)>tol and abs(p.nonreturn_gap)>tol)
        least=optimum(use,goal) if possible else None
        assert not full or least is not None
        if least is not None:
            assert np.isfinite(frac) and least/size>=frac-1.e-8
        assert clean>0
        if tol==0:
            np.testing.assert_allclose(frac,p.divisible,equal_nan=True,atol=1.e-8)
            np.testing.assert_allclose(np.nan if least is None else least/size,p.whole_min,equal_nan=True,atol=1.e-8)
        out.append(dict(u=p.u,m=p.m,h=p.h,tolerance=tol,initial=int(possible),full=full,
                        divisible=frac,whole=np.nan if least is None else least/size,
                        half_whole=int(least is not None and 2*least<=size),
                        half_fraction=int(frac<.5),any_whole=int(least is not None)))
    return out

def run(out,data):
    a=read(out/'Ranking_Cases.csv')
    a=a.loc[a.arm=='prior'].copy()
    detail=[]
    for k,g in a.groupby('panel',sort=False):
        bank=books(read(data/(k+'_Cash.csv')))
        z=read(out/(k+'_Prices.csv'))
        h=g.merge(z[KEY+['tm','market','prior','c','dv','y']],on=KEY,validate='one_to_one')
        assert len(h)==len(g)
        for p in h.itertuples(index=False):
            for item in frontier(p,bank):detail.append(dict(panel=k,**item))
    v=pd.DataFrame(detail)
    for col in ['initial','full','half_whole','half_fraction','any_whole']:
        assert not v.groupby(['panel','u','m'])[col].diff().gt(0).any()
    w=v.groupby(['panel','tolerance'],sort=False).agg(n=('u','size'),initial=('initial','sum'),full=('full','sum'),half_whole=('half_whole','sum'),half_fraction=('half_fraction','sum'),any_whole=('any_whole','sum')).reset_index()
    save(v,out/'Margin_Cases.csv')
    save(w,out/'Margin_Counts.csv')
    d=read(data/'Disclosure.csv')
    assert len(d)==744 and not d.duplicated(KEY).any()
    t=a[a.panel=='Transfer'].merge(d,on=KEY,validate='one_to_one')
    assert len(t)==99
    rows=[]
    for label,f in [('all',t.u.notna()),('post_complete',t.missing_post_rows==0),('both_complete',(t.missing_post_rows+t.missing_pre_rows)==0)]:
        g=t[f]
        rows.append(dict(sample=label,n=len(g),switch=g.switch.sum(),opportunity=g.opportunity.sum(),pressure=g.pressure.sum(),
            divisible10=g.divisible10.sum(),whole50=g.whole50.sum(),min_divisible=g.divisible.min(),min_whole=g.whole_min.min()))
    save(pd.DataFrame(rows),out/'Disclosure_Check.csv')
    records=[]
    for k,g in a.groupby('panel',sort=False):
        for label,grp in [('date',g.u),('issue',g.m),('month',g.u.str[:7])]:
            for key in sorted(grp.unique()):
                z=g[grp!=key]
                if len(z):
                    records.append(dict(panel=k,drop=label,key=key,n=len(z),full_gain=day(z,z.loss_gap).mean(),nonreturn_gain=day(z,z.nonreturn_gap).mean(),
                           change=day(z,z.nonreturn_gap-z.loss_gap).mean(),excess=100*day(z,z.switch-z.equal_loss).mean(),
                           raw_full=z.switch.mean(),raw_half=z.whole50.mean()))
    save(pd.DataFrame(records),out/'Ranking_Omissions.csv')
    print('Financial margins verified on',len(a),'distinct mixed comparisons',flush=True)
