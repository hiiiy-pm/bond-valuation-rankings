"""Reconstruct daily timing contrasts from local sources. Never outputs indicative PUs or DI bars."""
from TimingTapes import *
from DailySource import reference,gain
from zipfile import ZipFile

def paired(d,tag):
    a=d.copy()
    f=~a.passed
    j=gain(a,a.b)
    g=a.gh
    a['J']=j
    a['A']=np.where(f,g,j)
    a['orig']=a.A-j
    a['fail']=f.astype(int)
    a['bound']=abs(a.F-a.V)
    if tag in ('all','pre','post','missing'):
        return a
    w=a[tag+'_y']
    b=a[tag+'_b']
    mask=(a[tag+'_kept']>=3)&(a[tag+'_rem']>=30000)
    assert not (f&mask).any()
    a['add']=(~mask&~f).astype(int)
    a['jw']=gain(a,b)
    a['aw']=np.where(mask,a.jw,g)
    a['fix']=np.where(f,gain(a,w),j)
    a['fixed']=a.A-a.fix
    a['time']=a.fixed-a.orig
    a['window']=a.aw-a.jw
    a['entry']=a.window-a.fixed
    assert np.allclose(a.entry,np.where(a['add'],g-gain(a,w),0),atol=1.e-6)
    low=gain(a,a[tag+'_low'])
    high=gain(a,a[tag+'_high'])
    a['minJ']=np.where(f,np.minimum(low,high),j)
    a['maxJ']=np.where(f,np.maximum(low,high),j)
    assert ((a.fix>=a.minJ-1e-6)&(a.fix<=a.maxJ+1e-6)).all()
    a['absY']=abs(a.H-a.y)
    a['absW']=abs(a.H-w)
    a['nearer']=(a.absW<a.absY-1.e-6).astype(int)
    a['farther']=(a.absW>a.absY+1.e-6).astype(int)
    a['deltaAbs']=a.absW-a.absY
    a['flips']=((a.fix*a.A<0)&(abs(a.fix)>1e-6)&(abs(a.A)>1e-6)).astype(int)
    a['flipsW']=((a.jw*a.aw<0)&(abs(a.jw)>1e-6)&(abs(a.aw)>1e-6)).astype(int)
    return a

def reduce(d,fields,counts,design,tag,weights):
    a=d.copy()
    a['size1']=1
    ix=['panel','u']
    w=a.Q if weights=='volume' else a.size1
    a[fields]=a[fields].mul(w,axis=0)
    a['den']=w
    b=a.groupby(ix,sort=True)[['size1','den']+counts+fields].sum()
    b[fields]=b[fields].div(b.den,axis=0)
    return b.rename(columns={'size1':'N'}).reset_index().assign(design=design,clock=tag,weights=weights)

basic=['J','A','orig']
details=['fix','fixed','time','jw','aw','window','entry','minJ','maxJ','absY','absW','deltaAbs']
def summarize(z,dest):
    items=[];dist=[];bounds=[]
    def add(d,name,tag,weights=('equal','volume')):
        pre=paired(d,tag)
        full='fix' in pre
        fields=basic+(details if full else [])
        counts=['fail']+(['add','flips','flipsW','nearer','farther'] if full else [])
        for wt in weights:
            items.append(reduce(pre,fields,counts,name,tag,wt))
        if not full:return
        if name in ['main','short']:
            for k,g in sets(pre):
                if not len(g):continue
                dist.append(dict(sample=k,design=name,clock=tag,N=len(g),dates=g.u.nunique(),
                                 raw=g.absY.median(),window=g.absW.median(),
                                 nearer=g.nearer.sum(),farther=g.farther.sum(),
                                 single=(g[tag+'_n']==1).sum(),tickets=g[tag+'_n'].sum()))
    add(z,'original','all')
    a=z[z.tm<900].copy()
    add(a,'original','pre')
    add(z[z.tm>=900],'original','post')
    add(a[a.hour_y.isna()],'original','missing')
    for tag,(lo,hi) in WINDOWS.items():
        m=a[a[tag+'_y'].notna()]
        add(m,'main',tag)
        add(m[~m.passed],'short',tag,('equal',))
        add(z[(z.tm<hi)&z[tag+'_y'].notna()],'wide',tag)
        if tag in ['hour','di','last','late','five']:
            add(m[m.hour_y.notna()&m.di_y.notna()],'common',tag)
        if tag in ['hour','last','di','five','late','quarter','early']:
            inside=z[z.tm.between(900,959)&z[tag+'_y'].notna()]
            add(inside,'inside',tag)
            if tag in ['hour','di']:
                full=z[(z.tm<960)&z.hour_y.notna()&z.di_y.notna()]
                add(full,'shared',tag)
                add(full[full.tm>=900],'withinBoth',tag)
    for tag in ['hour','di']:
        h=paired(a,'pre')
        missing=h[tag+'_y'].isna()
        on=~h.passed
        base=gain(h,h[tag+'_y'])
        h['loMissing']=np.where(on,np.where(missing,-h.bound,base),h.J)
        h['hiMissing']=np.where(on,np.where(missing,h.bound,base),h.J)
        h['missingFail']=(on&missing).astype(int)
        for wt in ['equal','volume']:
            bounds.append(reduce(h,basic+['loMissing','hiMissing'],['fail','missingFail'],'bounds',tag,wt))
        # Preserve original passing observations even if they have no window print.
        add1=h[~(on&missing)].copy()
        add1['fix']=np.where(add1.passed,add1.J,gain(add1,add1[tag+'_y']))
        add1['fixed']=add1.A-add1.fix
        add1['time']=add1.fixed-add1.orig
        for wt in ['equal','volume']:
            items.append(reduce(add1,basic+['fix','fixed','time'],['fail'],'needed',tag,wt))
    save(pd.concat(items,ignore_index=True),dest/'ClockDaily.csv')
    save(pd.concat(bounds,ignore_index=True),dest/'MissingDaily.csv')
    save(pd.DataFrame(dist),dest/'Distances.csv')

def sets(d):
    for panel,g in d.groupby('panel'):
        yield panel,g
    for name,panels in [('Bills',BASE[:3]),('Coupons',BASE[3:])]:
        a=d[d.panel.isin(panels)]
        if len(a):yield name,a

def merged(cases,source):
    z=read(cases)
    marks,_=reference(source)
    a=z.merge(marks,how='left',on=KEY+['issue_type'],validate='1:1')
    print('Missing PUs',a.pu.isna().sum(),flush=True)
    assert a.pu.notna().all()
    a['H']=(a.pu-a.c)*1000
    a['gh']=gain(a,a.H)
    return a


def bars(path):
    assert sha(path)=='0acade0ab6e3f3165894dd86ca94c755f97ef8772c7c1faa8c7341a38160ecec'
    data={};cols=['symbol','date','time','open','high','low','close','vol','qty']
    with ZipFile(path) as f:
        files=sorted(n for n in f.namelist() if n.startswith('raw_data/DI1') and n.endswith('.csv'))
        assert len(files)==12
        for name in files:
            with f.open(name) as stream:
                a=pd.read_csv(stream,sep=';',decimal=',',encoding='utf-8-sig',names=cols,float_precision='round_trip')
            sym=Path(name).name.split('_')[0]
            assert a.symbol.eq(sym).all() and not a.duplicated(['date','time']).any()
            a['u']=pd.to_datetime(a.date,format='%d/%m/%Y').dt.strftime('%Y-%m-%d')
            a['minute']=a.time.str[:2].astype(int)*60+a.time.str[3:5].astype(int)
            ok=(a.minute.between(540,1079)&np.isfinite(a[cols[3:]]).all(axis=1)&a[cols[3:]].gt(0).all(axis=1)
                &a.low.le(a[['open','close']].min(axis=1))&a.high.ge(a[['open','close']].max(axis=1)))
            for u,b in a[ok].sort_values(['u','minute']).groupby('u'):
                ref=b[b.minute.between(970,979)]
                if not len(ref):continue
                data[sym,u]=(b.minute.to_numpy(),b.close.to_numpy()/100,np.average(ref.close/100,weights=ref.qty),len(ref))
    return data

def reprice(d,archive,dest):
    from datetime import date
    from HistoryInputs import term
    data=bars(archive)
    a=d[d.panel.isin(BASE[1:3])].copy()
    a=a.merge(load('Development')[['u','m','K']],on=['u','m'],validate='1:1',how='left')
    assert a.K.notna().all()
    bank=bank_for('Development26')
    rows=[]
    for p in a.itertuples():
        key='DI1'+'FGHJKMNQUVXZ'[int(p.m[5:7])-1]+p.m[2:4],p.u
        if key not in data: continue
        mins,rate,ref,nref=data[key]
        t,q,k=bank[p.u,p.m]
        assert term(date.fromisoformat(p.u),date.fromisoformat(p.m))==p.K
        for clock in ('all','hour'):
            ind=t//60>p.tm
            if clock=='hour':ind=ind&(t>=54000)&(t<57600)
            if not ind.any():continue
            t0=t[ind]//60
            idx=np.searchsorted(mins,t0,side='left')-1
            if min(idx)<0:continue
            lag=t0-mins[idx]
            if max(lag)>5:continue
            price=k[ind]*1.e-8
            y=np.expm1(np.log(1000/price)*(252./p.K))
            adj=1000*np.exp(-np.log1p(y+ref-rate[idx])*(p.K/252.))
            base=(np.average(price,weights=q[ind])-p.c)*1000
            assert abs(base-(p.y if clock=='all' else p.hour_y))<1.e-6
            match=(np.average(adj,weights=q[ind])-p.c)*1000
            rows.append(dict(panel=p.panel,u=p.u,tm=p.tm,clock=clock,V=p.V,F=p.F,H=p.H,J=abs(p.b-p.V)-abs(p.b-p.F),
                             A=abs(p.b-p.V)-abs(p.b-p.F) if p.passed else p.gh,fail=int(not p.passed),
                             raw=base,adj=match,Q=p.Q,lag=max(lag),nref=nref,trades=ind.sum()))
    z=pd.DataFrame(rows)
    z['fix']=np.where(z.fail,gain(z,z.raw),z.J)
    z['adjusted']=np.where(z.fail,gain(z,z.adj),z.J)
    z['fixed']=z.A-z.fix
    z['rate']=z.A-z.adjusted
    z['impact']=z['rate']-z.fixed
    z['absRaw']=abs(z.raw-z.H)
    z['absAdj']=abs(z.adj-z.H)
    z['absChange']=z.absAdj-z.absRaw
    daily=[];coverage=[]
    for which,a0 in [('pre',a[a.tm<900]),('inside',a[a.tm.between(900,959)]),('wide',a[a.tm<960]),('any',a)]:
        for tag in ['all','hour']:
            eligible=a0 if tag=='all' else a0[a0.hour_y.notna()]
            m=z[z.clock==tag]
            c=m[{'pre':m.tm<900,'inside':m.tm.between(900,959),'wide':m.tm<960,'any':m.tm>=0}[which]]
            for kind,sub in [('complete',c),('strict',c[(c.lag<=1)&(c.nref==10)]),('fail',c[c.fail==1])]:
                if not len(sub):continue
                for wt in ['equal','volume']:
                    daily.append(reduce(sub,['J','A','fix','adjusted','fixed','rate','impact','absRaw','absAdj','absChange'],
                                ['fail','trades'],which+'_'+kind,tag,wt))
                for name,panels in [('Bills',BASE[1:3])]+[(p,[p]) for p in BASE[1:3]]:
                    k=sub[sub.panel.isin(panels)]
                    if not len(k):continue
                    e=eligible[eligible.panel.isin(panels)]
                    coverage.append(dict(sample=name,origin=which,clock=tag,rule=kind,eligible=len(e),eligible_fail=(~e.passed).sum(),
                            N=len(k),days=k.u.nunique(),fail=k.fail.sum(),tickets=k.trades.sum(),first=k.u.min(),last=k.u.max(),
                            minBars=k.nref.min(),medianRaw=k.absRaw.median(),medianAdj=k.absAdj.median()))
    save(pd.concat(daily,ignore_index=True),dest/'RateDaily.csv')
    save(pd.DataFrame(coverage),dest/'RateCoverage.csv')
    print('DI1 completed',len(z),'comparisons including repetitions',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--di',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    z=merged(a.cases,a.source)
    summarize(z,a.out)
    if a.di:reprice(z,a.di,a.out)
