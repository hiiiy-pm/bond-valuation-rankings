"""Follow-up date omissions and correction components. Aggregate output only."""
from TrainingSource import *
from DataFiles import Folder
from TimingStats import intervals
def explain(dest,paired,cases,source=None,parts=('mix','drop')):
    drops=[];mixture=[]
    for origin,a,z in levels(dest,paired,cases,source):
        if origin=='E':continue
        fields={'J':ar(a.j)}
        if source is not None:fields['A']=ar(a.h)
        if origin=='L' and 'mix' in parts:
            m=a[ID].merge(read(dest/'Swaps.csv'),on=ID,how='left',validate='1:1')
            assert m.notna().all().all()
            for i,key in enumerate(['Matched','Late']):
                assert np.allclose(m['V'+str(i)],z[key][0],rtol=1e-10,atol=1e-5)
                assert np.allclose(m['d'+str(i)*2],z[key][1],rtol=1e-10,atol=1e-5)
            p=a[['u']].copy()
            for n,y in fields.items():
                def score(i,j):
                    return .5*sum([abs(v-y)-abs(v+ar(m['d'+str(i)+str(j)])-y) for v in [ar(m.V0),ar(m.V1)]])
                g0,g1=score(0,0),score(1,1)
                orders=.5*(score(1,0)-g0+g1-score(0,1))
                def actual(k):
                    v,f=z[k]
                    return abs(v-y)-abs(v+f-y)
                total=actual('Late')-actual('Matched')
                p[n+'Total']=total
                p[n+'Baseline']=total-g1+g0
                p[n+'Weights']=orders
                p[n+'Scenarios']=g1-g0-orders
                p[n+'Adjustment']=g1-g0
            for group,mask in [('Eligible',a.tm<885),('Paired',a.tm>=0)]:
                q=p[mask].groupby('u',as_index=False).mean()
                q.insert(0,'group',group)
                mixture.append(q)
        if 'drop' not in parts:continue
        cols=['u','m','kind','fit']
        for g in range(1,11):
            fit=pd.concat([read(dest/('Drop%04d_%02d.csv'%(yr,g))) for yr in (2024,2025,2026)])
            assert (fit.omitted==g).all()
            fit=fit[fit.kind==origin]
            for k in ['Matched','Late']:
                t=a[ID].merge(fit[fit.fit==k],on=ID,how='left',validate='1:1')
                assert t.V.notna().all() and t.F.notna().all()
                q=a[['u']].copy()
                for n,y in fields.items():q[n]=abs(ar(t.V)-y)-abs(ar(t.F)-y)
                for group,mask in [('Daily',a.tm>=0)] if origin=='Orig' else [('Eligible',a.tm<885),('Paired',a.tm>=0)]:
                    for per in ['Pooled','2024','2025','2026']:
                        select=mask if per=='Pooled' else (mask&a.u.str.startswith(per))
                        v=q[select].groupby('u').mean()
                        drops.append(dict(group=group,period=per,omit=g,fit=k,n=select.sum(),days=len(v),**v.mean().to_dict()))
    return (pd.concat(mixture,ignore_index=True) if mixture else None,pd.DataFrame(drops))
def summarise(mix,drops,dest):
    if mix is not None:
        rows=[]
        for gr,d in mix.groupby('group'):
            for yr,t in [('Pooled',d),*list(d.groupby(d.u.str[:4]))]:
                t=t.sort_values('u')
                assert t.u.is_unique
                for n in 'JA':
                    assert np.allclose(t[n+'Weights']+t[n+'Scenarios'],t[n+'Adjustment'])
                    assert np.allclose(t[n+'Total'],t[n+'Adjustment']+t[n+'Baseline'])
                for v in intervals(t,[k for k in t.columns if k not in ['u','group']],10):
                    rows.append(dict(group=gr,period=yr,days=len(t),**v))
        s=pd.DataFrame(rows)
        ref=read(dest/'Steps.csv').query("origin=='L' and first=='Matched' and second=='Late'")
        for v in s.itertuples():
            k=ref[(ref.group==v.group)&(ref.period==v.period)].iloc[0]
            item=v.measure[1:]
            if item in ['Total','Adjustment','Baseline']:
                key={'Total':'','Adjustment':'adj','Baseline':'base'}[item]+v.measure[0]
                assert abs(k[key]-v.point)<1e-5
        save(s,dest/'Components.csv')
    if len(drops):
        assert len(drops)==240
        drops['D']=drops.A-drops.J
        save(drops,dest/'Omissions.csv')
def run(dest,paired,cases,source=None,archive=CHECK/'Derived'):
    if source:
        x,y=explain(dest,paired,cases,source)
        save(x,dest/'MixDaily.csv');save(y,dest/'OmitScores.csv')
    else:
        u,v=explain(dest,paired,cases)
        with Folder(archive) as z:
            x,y=(read(io.BytesIO(z.read(n+'.csv'))) for n in ['MixDaily','OmitScores'])
        for cash,full in [(u,x),(v,y)]:
            pd.testing.assert_frame_equal(cash,full[cash.columns],check_dtype=False,check_exact=False,atol=1.e-5,rtol=1.e-8)
    summarise(x,y,dest)
    print('Verified component identities and 10 training omissions',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['out','paired','cases']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--source',type=Path)
    p.add_argument('--archive',type=Path,default=CHECK/'Derived')
    a=p.parse_args();run(a.out,a.paired,a.cases,a.source,a.archive)
