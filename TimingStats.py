"""Paired date inference, eligibility checks and timing tables. Offline."""
from TimingSource import *
from DataFiles import Folder
from functools import lru_cache
import io

@lru_cache(maxsize=6)
def freq(n,k):
    # Same circular draws as DailyStats.simulate. Keep only visit counts.
    rng=np.random.default_rng(1625)
    starts=rng.integers(n,size=(9999,(n+k-1)//k),dtype=np.int32)
    w=np.zeros((9999,n),dtype=np.uint16)
    for j in range(0,9999,256):
        b=starts[j:j+256]
        ix=((b[:,:,None]+np.arange(k,dtype=np.int32))%n).reshape(len(b),-1)[:,:n]
        np.add.at(w[j:j+256],(np.arange(len(b))[:,None],ix),1)
    assert (w.sum(axis=1)==n).all()
    return w

def intervals(g,fields,k):
    v=g[fields].to_numpy(dtype='float64')
    n=len(g)
    b=freq(n,k)@v/n
    qs=np.quantile(b,[.025,.975,.0125,.9875],axis=0)
    omit=(v.sum(axis=0)-v)/(n-1)
    return [dict(measure=f,point=v[:,i].mean(),lo=qs[0,i],hi=qs[1,i],pairLo=qs[2,i],pairHi=qs[3,i],
                 omitMin=omit[:,i].min(),omitMax=omit[:,i].max()) for i,f in enumerate(fields)]

def check(z,day):
    for name,d in z.groupby('panel'):
        d=d.copy()
        d['fail']=~d.passed
        d['J']=gain(d,d.b)
        d['N']=1
        for clk in ['all','hour','di','last','early','late','quarter','five','next','next60']:
            if clk=='all':
                subset=d.copy()
                cols=['N','fail','J']
            else:
                subset=d[(d.tm<900)&d[clk+'_y'].notna()].copy()
                subset['fix']=np.where(subset.passed,subset.J,gain(subset,subset[clk+'_y']))
                subset['jw']=gain(subset,subset[clk+'_b'])
                subset['add']=subset.passed&((subset[clk+'_rem']<30000)|(subset[clk+'_kept']<3))
                cols=['N','fail','add','J','fix','jw']
            s=subset.groupby('u').agg({i:('sum' if i in ['N','fail','add'] else 'mean') for i in cols})
            flag=(day.panel==name)&(day.clock==clk)&(day.weights=='equal')&(day.design==('main' if clk!='all' else 'original'))
            b=day[flag].set_index('u').sort_index()
            assert s.index.equals(b.index) and np.allclose(s[cols],b[cols],atol=1e-5,rtol=1e-8)
    assert np.allclose(day.A-day.J,day.orig)
    m=day.dropna(subset=['window'])
    assert np.allclose(m.orig+m.time+m.entry,m.window)
    assert np.allclose(m.aw-m.jw,m.window)
    assert np.allclose(m.A-m.fix,m.fixed)
    assert ((m.minJ<=m.fix+1e-6)&(m.maxJ>=m.fix-1e-6)).all()

def calculate(dest,path):
    dest.mkdir(exist_ok=True,parents=True)
    df={}
    with Folder(path) as z:
        for name in z.namelist():
            df[name[:-4]]=read(io.BytesIO(z.read(name)))
    check(read(dest/'ClockCases.csv'),df['ClockDaily'])
    for key in ['RateCoverage','Distances']:save(df.pop(key),dest/(key+'.csv'))
    intervals_all=[];points=[]
    both=['J','A','orig','fix','fixed','time','jw','aw','window','entry']
    counts=['N','fail','add','flips','flipsW','nearer','farther','missingFail','trades','exact',
            'preN','preF','insideN','insideF','after16N','after16F']
    def report(g,meta,fields,ks):
        g=g.sort_values('u')
        assert g.u.is_unique
        n=len(g)
        info=dict(meta,days=n,first=g.u.min(),last=g.u.max())
        info.update({k:g[k].sum() for k in counts if k in g and g[k].notna().all()})
        points.append(dict(info,**g[fields].mean().to_dict()))
        for k in ks:
            if n<30:continue
            for v in intervals(g,fields,k):
                intervals_all.append(dict(meta,days=n,block=k,**v))
    for key,a in df.items():
        print('Estimating',key,len(a),flush=True)
        if key=='OriginDaily':assert np.allclose(a.orig,a.preShift+a.insideShift+a.after16Shift)
        for (design,clock,wt),q in a.groupby(['design','clock','weights']):
            for sm,g in sets(q):
                meta=dict(family=key,sample=sm,design=design,clock=clock,weights=wt)
                cols=[k for k in a.columns if k not in ['u','panel','den','design','clock','weights']+counts and g[k].notna().all()]
                ks=[]
                if key=='ClockDaily':
                    if clock=='hour' and design in ['main','wide','inside']:ks=[5,10,20] if design=='main' else [10]
                    elif clock in ['all','pre','post','missing','hour','di'] or (sm in ['Bills','Coupons'] and design in ['main','wide']):ks=[10]
                if key in ['OriginDaily','RateDaily','BridgeDaily'] and (sm in ['Bills','Coupons','AllBills24','Coupons24','Development26']):ks=[10]
                report(g,meta,cols,ks)
    c=df['ClockDaily']
    for wt in ['equal','volume']:
        a=c[c.weights==wt]
        for label,sel1,sel2 in [('inside_minus_pre',('inside','hour'),('main','hour')),
                   ('di_minus_hour',('common','di'),('common','hour')),
                   ('di_minus_hour_wide',('shared','di'),('shared','hour'))]:
            for sm,g in sets(a):
                group=lambda spec:g[(g.design==spec[0])&(g.clock==spec[1])].set_index('u').sort_index()
                left=group(sel1);right=group(sel2)
                u=left.index.intersection(right.index)
                if label.startswith('di_'):
                    assert left.index.equals(right.index) and np.allclose(left.N,right.N) and np.allclose(left.A,right.A)
                if not len(u):continue
                s=(left.loc[u,both]-right.loc[u,both]).reset_index()
                for k in ['fixed','time','window']:
                    s[k+'1']=left.loc[u,k].values
                    s[k+'2']=right.loc[u,k].values
                report(s,dict(family='Differences',sample=sm,design=label,clock='paired',weights=wt),list(s.columns[1:]),[10])
    save(pd.DataFrame(points),dest/'Results.csv')
    save(pd.DataFrame(intervals_all),dest/'Intervals.csv')
    print('Timing checked',len(points),'point rows and',len(intervals_all),'interval rows',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--summaries',type=Path,default=ROOT/'Timing/Summaries')
    a=p.parse_args()
    calculate(a.out,a.summaries)
