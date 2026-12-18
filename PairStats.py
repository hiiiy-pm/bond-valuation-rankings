"""Point estimates, paired intervals, omitted dates and maturities. No individual PU output."""
from PairSource import *
from DataFiles import Folder
from TimingStats import intervals
def audit(raw,c):
    # Verify every common-window cash score, on the exact support used for paired PU summaries.
    for label,d in [('main',c[c.lateJ.notna()]),('eligible',c[(c.tm<885)&c.lateJ.notna()]),
                    ('lateGroup',c[(c.tm>=900)&c.lateJ.notna()])]:
        z=d.copy()
        for key in ['E','L']:
            z[key+'J']=G(z,key,z.lateJ)
        g=z.groupby(['panel','u']).agg(num=('u','size'),fail=('lateFail','sum'),EJ=('EJ','mean'),LJ=('LJ','mean'))
        base=raw[raw.test==label].set_index(['panel','u']).sort_index()
        assert base.index.equals(g.index)
        assert np.allclose(base[g.columns].values,g.values,atol=1e-5,rtol=1e-8)
    assert np.allclose(raw.EA-raw.EJ,raw.ED)
    assert np.allclose(raw.LA-raw.LJ,raw.LD)
    assert np.allclose(raw.LD-raw.ED,raw['diff'])
    assert np.allclose(raw.dA-raw.dJ,raw['diff'])
    assert (raw.moved==raw.fall+raw.rise).all() and (raw.moved<=raw.fail).all()
    v=raw[raw.test.isin(['main','eligible','lateGroup'])]
    assert np.allclose(v.combined,v.horizon+v.screen+v.aging+v.news)
    assert np.allclose(v['diff'],v.aging+v.news)
def run(dest,archive):
    with Folder(archive) as z:
        raw=read(io.BytesIO(z.read('PairDaily.csv')))
        omit=read(io.BytesIO(z.read('PairOmit.csv')))
    cash=read(dest/'CashPairs.csv')
    audit(raw,cash)
    pts=[];ci=[]
    def calc(label,sm,u,fields,ks):
        u=u.sort_values('u')
        assert u.u.is_unique and u[fields].notna().all().all()
        info=dict(test=label,sample=sm,days=len(u))
        totals={k:u[k].sum() for k in ['num']+counts if k in u}
        pts.append(dict(info,**totals,**u[fields].mean().to_dict()))
        if len(u)>=30:
            for k in ks:
                for row in intervals(u,fields,k):ci.append(dict(info,block=k,**row))
    annual=['AllBills24','Development25','Development26','Bills23H2','OtherBills25']
    for label,g in raw.groupby('test'):
        for sm,u in scopes(g):
            key=label in ['main','eligible','oldLate','lateGroup','clockFit','clockReady','event']
            ks=[10] if key or sm in ['Bills','AllBills24'] else []
            if label in ['main','eligible'] and sm in ['Bills','AllBills24']:ks=[5,10,20]
            calc(label,sm,u,cols+(extra if 'combined' in u and u.combined.notna().all() else []),ks)
    for sm,gr in scopes(raw):
        for test,l,e in [('reclock','oldLate','oldEarly'),('sameWindow','lateGroup','pre'),('sameOld','lateOldCommon','preOldCommon')]:
            d=gr[gr.test==l].set_index('u')
            v=gr[gr.test==e].set_index('u')
            idx=d.index.intersection(v.index)
            dd=d.loc[idx];vv=v.loc[idx]
            g=pd.DataFrame(dict(earlyAtE=vv.ED,earlyAtL=vv.LD,lateAtE=dd.ED,lateAtL=dd.LD,
                           resetGap=dd.ED-vv.ED,actualGap=dd.LD-vv.LD,net=dd['diff']-vv['diff'],
                           lateMove=dd['diff'],earlyMove=vv['diff']))
            assert np.allclose(g.actualGap-g.resetGap,g.net)
            calc(test,sm,g.reset_index(),list(g.columns),[10])
        for name,outer,inner in [('path','main','pathMid'),('readyPath','eligible','pathReady'),('latePath','lateGroup','pathLate')]:
            x=gr[gr.test==outer].set_index('u').sort_index()
            y=gr[gr.test==inner].set_index('u').sort_index()
            assert x.index.equals(y.index) and np.array_equal(x[['num','fail']],y[['num','fail']])
            q=pd.DataFrame(dict(pre=y.ED-x.ED,cross=y.LD-y.ED,post=x.LD-y.LD))
            q['excess']=q.cross-(q.pre+q.post)/2.
            assert np.allclose(q.pre+q.cross+q.post,x['diff'])
            calc(name,sm,q.reset_index(),list(q.columns),[10])
    a=pd.DataFrame(pts)
    assert abs(a.loc[(a.test=='reclock')&(a['sample']=='Bills'),'actualGap'].item()+31.519666)<1.e-5
    save(a,dest/'Pairs.csv')
    save(pd.DataFrame(ci),dest/'PairIntervals.csv')
    save(omit,dest/'PairMaturity.csv')
    cov=[]
    for sm,g in scopes(cash):
        for label,sub in [('all',g),('pre',g[g.tm<900]),('late',g[g.tm>=900])]:
            q=sub[sub.lateJ.notna()]
            cov.append(dict(sample=sm,group=label,initial=len(sub),pairs=len(q),excluded=len(sub)-len(q),
                   active=q.u.nunique(),maturities=q.m.nunique(),ready=(q.tm<885).sum(),pending=(q.tm>=915).sum(),
                   earlyQ=q.ownQ.median(),duringQ=q.addedQ.median(),laterQ=q.lateQ.median(),
                   noOwn=(q.ownQ==0).sum(),noUpdates=(q.addedQ==0).sum(),
                   firstFails=q.earlyFail.sum(),shortFails=q.shortFail.sum(),lateFails=q.lateFail.sum()))
    save(pd.DataFrame(cov),dest/'PairCoverage.csv')
    print('Verified paired controls,',len(pts),'estimates and',len(ci),'intervals',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--summaries',type=Path,default=P/'Derived')
    a=p.parse_args()
    run(a.out,a.summaries)
