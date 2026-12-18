"""Optional direct-source verification for the daily PU experiment.

Inputs are a locally held PYield data release and, optionally, the original five
ANBIMA bulletins. No price series or copies of those files are written here.
"""
from pathlib import Path
from DataFiles import Folder
import argparse,hashlib,io,zipfile,json,gzip,math
import numpy as np
import pandas as pd
from HistoryInputs import flows,present,count,verify_bytes,br,decoded
from price_model import read,save

ROOT=Path(__file__).resolve().parent
SUP=ROOT/'Daily'
KEY=['u','m','code']
BASE=['AllBills24','Development25','Development26','Coupons23H2','Coupons24','Coupons25','Coupons26']
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inputs(cases,extra):
    a=read(cases)
    b=read(extra)
    assert len(a)==7243 and len(b)==1086
    cov=read(ROOT/'Institution/CVM_medians.csv')
    b=b.merge(cov,on=KEY,how='left',validate='1:1')
    z=pd.concat([a,b],ignore_index=True)
    assert not z.duplicated(KEY).any()
    assert z[['V','F','dv','raw','fallback','gj','after','lost','before']].notna().all().all()
    assert z.u.nunique()==855 and (z.dv>0).all() and z.median_price.count()==217
    assert set(z.panel)==set(BASE)
    with Folder(SUP/'Session') as f:
        ledger=pd.read_csv(io.BytesIO(f.read('ledger.csv')))
        assert ledger.day.is_unique and sorted(set(z.loc[z.session_n.isna(),'u']))==sorted(ledger.day)
        docs=[]
        for t in ledger.itertuples():
            raw=f.read(t.entry)
            assert hashlib.sha256(raw).hexdigest()==t.sha256
            assert verify_bytes(raw,t.day,None)
            for l in decoded(raw):
                if l[0]!='1' or l[1].strip() not in ['100000','950199']:continue
                if len(l)==29:
                    if not any(x.strip() for x in l[4:16]):l.insert(4,'')
                    elif not any(x.strip() for x in l[17:]):l.append('')
                if len(l)==28 and not any(x.strip() for x in l[4:]):l+=['','']
                assert len(l)==30,(t.day,l)
                docs.append([t.day,str(br(l[2])),int(l[1]),count(l[12]),count(l[14])])
    z=z.merge(pd.DataFrame(docs,columns=KEY+['sn','sq']),on=KEY,how='left',validate='1:1')
    for i,k in [('sn','session_n'),('sq','session_q')]:
        both=z[i].notna()&z[k].notna()
        assert z.loc[both,i].eq(z.loc[both,k]).all()
        z[k]=z[k].fillna(z[i])
    assert z.session_n.ge(z.priced_n).all() and z.session_q.ge(z.priced_q).all()
    assert z.Q.le(z.priced_q).all() and z.npost.le(z.priced_n).all()
    return z

def reference(file,official=None):
    record=json.loads((SUP/'Record.json').read_text('utf8'))
    assert sha(SUP/'Plan.md')==record['plan']
    assert sha(file)==record['source']['sha256'], 'Use the recorded snapshot for the audit.'
    a=pd.read_parquet(file)
    assert len(a)==80225
    a=a.loc[a.titulo.isin(['LTN','NTN-F'])].rename(columns={'data_referencia':'u','data_vencimento':'m','titulo':'issue_type','codigo_selic':'code'}).copy()
    a.issue_type=a.issue_type.str.replace('-','')
    assert not a.duplicated(KEY).any() and len(a)==29510 and a.u.nunique()==1735
    assert a.issue_type.map({'NTNF':950199,'LTN':100000}).eq(a.code).all()
    assert a.pu.gt(0).all() and np.isfinite(a.taxa_indicativa).all()
    a['gap']=[abs(present(flows(row.u,row.m,row.issue_type),math.log1p(row.taxa_indicativa))-row.pu) for row in a.itertuples()]
    assert a.gap.max()<1.01e-6
    a[['u','m']]=a[['u','m']].astype(str)
    qa=a.groupby([a.u.str[:4].rename('year'),'issue_type']).agg(observations=('pu','size'),days=('u','nunique'),max_error=('gap','max')).reset_index()
    if official:
        rows=[]
        for t in json.loads((ROOT/'Institution/ANBIMA_sources.json').read_text('utf8')):
            f=official/t['gz_file']
            content=gzip.decompress(f.read_bytes()) if f.exists() else (official/t['original_name']).read_bytes()
            assert hashlib.sha256(content).hexdigest()==t['sha256']
            for line in content.decode('latin1').splitlines():
                l=line.split('@')
                if l[0] not in ('LTN','NTN-F'):continue
                assert l[1]==t['reference_day']
                key=[pd.to_datetime(z,format='%Y%m%d').strftime('%Y-%m-%d') for z in [l[1],l[4]]]
                rows.append([*key,int(l[2]),float(l[8].replace(',','.')),float(l[7].replace(',','.'))/100])
        h=pd.DataFrame(rows,columns=KEY+['official','rate']).merge(a,how='left',on=KEY,validate='1:1')
        assert len(h)==85 and h.u.nunique()==5 and h.pu.eq(h.official).all()
        assert not len(a[a.u.isin(h.u)])-len(h)
        assert h.rate.sub(h.taxa_indicativa).abs().max()<1.e-14
        print('Five source days, matched by code:',h.groupby('code').size().to_dict())
    return a[KEY+['pu','issue_type']],qa

def gain(z,p):
    return np.abs(p-z.V)-np.abs(p-z.F)

def panels(z):
    for k in BASE:yield k,z[z.panel==k].copy()
    for k in ['LTN','NTNF']:yield k,z[z.issue_type==k].copy()
    yield 'OriginalCoupons',z[(z.code==950199)&(z.panel!='Coupons25')].copy()
    yield 'Original663',z[z.orig.eq(1)].copy()

def score(z):
    z=z.copy()
    h=(z.pu-z.c)*1000
    z['gh']=gain(z,h)
    z['ga']=np.where(z.after,z.gf,z.gh)
    z['gc']=np.where(z.lost,z.gh,z.gj)
    z['gn']=np.where(z.before,z.g0,z.gh)
    z['shift']=z.ga-z.gj
    z['new']=z.gc-z.gj
    z['old']=z.ga-z.gc
    assert np.allclose(z['shift'],z['new']+z.old)
    z['fail']=~z.after
    z['pre']=~z.before
    assert (z.lost==((~z.after)&z.before)).all()
    z['same_day']=(z.session_n>=3)&(z.session_q>=30000)
    z['session']=np.where(z.same_day,z.g0,z.gh)
    z['priced']=np.where((z.priced_n>=3)&(z.priced_q>=30000),z.g0,z.gh)
    z['sessionfail']=~z.same_day
    z['sessionchange']=z.session-z.g0
    z['switch']=((z.ga*z.gj)<0)&(abs(z.ga)>1.e-6)&(abs(z.gj)>1.e-6)
    z['large']=z.switch&(abs(z.ga)>=z.dv)&(abs(z.gj)>=z.dv)
    z['va']=abs(np.where(z.after,z.B,h)-z.V)
    z['vj']=abs(z.fallback-z.V)
    z['official5']=z.u.isin(['2026-12-10','2026-12-11','2026-12-14','2026-12-15','2026-12-16'])
    z['fund']=z.median_price.notna()
    z['calendar_end']=pd.to_datetime(z.u).dt.is_month_end
    z['month']=z.u.str[:7]
    z['pugap']=abs(z.median_price-z.pu)
    z['fundscore']=np.where(z.after,z.gf,gain(z,1000*(z.median_price-z.c)))
    z['valid_gap']=z.pugap<1.e-5
    z['old_switch']=z.switch&z.pre
    z['positive']=z.switch&(z.ga>0)
    z['gapdv']=abs(h-z.raw)/z.dv
    z['proj']=(z.F-z.V)*np.sign(h-z.raw)
    z['canmove']=(np.maximum(h,z.raw)>np.minimum(z.V,z.F))&(np.minimum(h,z.raw)<np.maximum(z.V,z.F))&z.fail
    return z

def path(z,scope):
    # Within a fixed set of failures, use a common fraction of the move
    # from the transaction price to the daily mark. Exact affine segments.
    ok=z.fail if scope=='all' else z.lost
    n=z.u.nunique()
    w=(1/(n*z.groupby('u').u.transform('size'))).values
    y=z.fallback.values
    h=(z.pu.values-z.c.values)*1000
    delta=np.where(ok,h-y,0.)
    V=z.V.values;F=z.F.values
    def evaluate(t):
        p=y+t*delta
        return w@(np.abs(p-V)-np.abs(p-F))
    nodes=[0.,1.]
    use=delta!=0
    for target in (V,F):
        a=(target[use]-y[use])/delta[use]
        nodes.extend(a[(a>0)&(a<1)])
    x=np.unique(nodes)
    val=np.array([evaluate(t) for t in x])
    assert abs(val[0]-w@z.gj.values)<1.e-7
    assert abs(val[-1]-w@(z.ga if scope=='all' else z.gc).values)<1.e-7
    roots=[]
    near=np.abs(val)<1.e-9
    assert not near.any(), 'Extend audit to any tied knots or segments.'
    for j in np.flatnonzero(val[:-1]*val[1:]<0):
        t=x[j]-val[j]*(x[j+1]-x[j])/(val[j+1]-val[j])
        assert abs(evaluate(t))<1.e-7 and x[j]<t<x[j+1]
        assert evaluate((t+x[j])/2)*evaluate((t+x[j+1])/2)<0
        roots.append(t)
    mid=(x[:-1]+x[1:])/2
    for j in np.unique(np.linspace(0,len(mid)-1,min(100,len(mid)),dtype=int)):
        assert abs(evaluate(mid[j])-.5*(val[j]+val[j+1]))<1.e-7
    return dict(scope=scope,knots=len(x),minimum=val.min(),maximum=val.max(),start=val[0],end=val[-1],
        crossings=len(roots),first=roots[0] if roots else np.nan,last=roots[-1] if roots else np.nan,
        roots='|'.join('%.12f'%t for t in roots),**{f'value{i}':evaluate(i/10.) for i in range(1,10)})

def restrict(z):
    # An additional, explicitly exploratory common timing exercise.
    from InstitutionInputs import official
    import FRL
    rows=[]
    for name in BASE:
        if name.startswith('Development'):bank=FRL.data('Development')[1]
        elif name=='Coupons26':bank=FRL.data('Coupon')[1]
        else:
            year=2023 if name=='Coupons23H2' else 2025 if name=='Coupons25' else 2024
            asset='LTN' if name=='AllBills24' else 'NTNF'
            bank=official(asset,year)[0]
        for p in z[(z.panel==name)&(z.tm<1020)].itertuples():
            t,q,k=bank[p.u,p.m]
            pre=t//60<=p.tm
            later=~pre
            recurring=(q>1000)&np.isin(k,k[pre&(q>1000)])
            assert later.sum()==p.npost and q[later&~recurring].sum()==p.remaining
            for tag,lo in [('through1815',0),('lateonly',16*3600)]:
                # 18:15 is a contribution deadline, not a closing price time.
                mask=later&(t>=lo)&(t<1095*60)
                if not mask.any():continue
                keep=mask&~recurring
                def avg(ind):
                    return (np.average(k[ind]*1.e-8,weights=q[ind])-p.c)*1000
                y=avg(mask)
                before=mask.sum()>=3 and q[mask].sum()>=30000
                after=keep.sum()>=3 and q[keep].sum()>=30000
                ref=avg(keep) if after else y
                gj=abs(ref-p.V)-abs(ref-p.F)
                ga=gj if after else p.gh
                rows.append([name,p.issue_type,p.u,tag,gj,ga,ga-gj,(ga-gj) if before else 0.,p.gj,p.ga])
    return pd.DataFrame(rows,columns=['panel','issue_type','u','window','gj','ga','change','new','paired_j','paired_a'])

METRICS=['g0','gf','gj','gc','ga','gn','gh','shift','new','old','session','priced','sessionchange','va','vj']
COUNTS=['lost','fail','pre','sessionfail','switch','large','positive','old_switch']
def aggregate(z):
    a=z.groupby('u')
    return pd.concat([a.size().rename('n'),a[COUNTS].sum(),a[METRICS].mean()],axis=1).reset_index()

def sensitivities(z):
    # No PU levels in these summaries.
    rows=[]
    for k,b in panels(z):
        masks={'all':b.tm>=0,'before17':b.tm<1020,'before1815':b.tm<1095,'before16':b.tm<960,
               'exclude_five':~b.official5,'outside_fund':~b.fund,'fund':b.fund,
               'no_calendar_end':~b.calendar_end,'early':b.tm<900,'late':b.tm>=1020,
               'before12_01':b.tm<=720,'first_half':b.u.str.slice(5,7).astype(int)<=6,
               'second_half':b.u.str.slice(5,7).astype(int)>6}
        for tag,ind in masks.items():
            a=b[ind]
            if not len(a): continue
            y=aggregate(a)
            y.insert(0,'panel',k)
            y.insert(1,'spec',tag)
            rows.append(y)
    return pd.concat(rows,ignore_index=True)


def additional(z,dest):
    # Exploratory checks, separate from the locally recorded specification.
    days=set(z.loc[z.code==100000,'u'])&set(z.loc[z.code==950199,'u'])
    grid=[];wgt=[]
    for k,b in panels(z):
        y=b.fallback.to_numpy()
        h=(b.pu.to_numpy()-b.c.to_numpy())*1000
        w=1/b.u.nunique()/b.groupby('u').u.transform('size').to_numpy()
        v=b.V.to_numpy();f=b.F.to_numpy()
        for scope,mask in [('all',b.fail),('new',b.lost)]:
            dx=np.where(mask,h-y,0.)
            def fn(t):
                p=y+t*dx
                return w@(np.abs(p-v)-np.abs(p-f))
            for t in np.linspace(0,1,201):
                grid.append((k,scope,t,fn(t)))
        sets={'all':b,'same_dates':b[b.u.isin(days)],'maturity_1to5':b[(b.years>=1)&(b.years<=5)],
              'year_overlap':b[b.u.str[:4].isin(['2024','2025'])&b.u.isin(days)],
              'outside_collation':b[~b.official5&~b.fund],
              'range_check':b[(b.raw/1000+b.c).between(50,2000)&(b.B/1000+b.c).between(50,2000)]}
        for tag,s in sets.items():
            if not len(s):continue
            g=s.groupby('u')
            w1=s.Q/g.Q.transform('sum')
            a=g[['gj','ga','g0','gc','gn','session','priced']].mean()
            a['n']=g.size()
            a['priced_fail']=((s.priced_q<30000)|(s.priced_n<3)).groupby(s.u).sum()
            a['whole_fail']=g.sessionfail.sum()
            a['pre_fail']=g.pre.sum()
            a['all_fail']=g.fail.sum()
            for c in ['gj','ga','g0','gc','gn','session']:
                a[c+'_volume']=(s[c]*w1).groupby(s.u).sum()
            a['volume_change']=a.ga_volume-a.gj_volume
            a['change']=a.ga-a.gj
            a['panel']=k
            a['spec']=tag
            wgt.append(a.reset_index())
    save(pd.DataFrame(grid,columns=['panel','scope','fraction','gain']),dest/'PricePath.csv')
    save(pd.concat(wgt,ignore_index=True),dest/'WeightsDay.csv')

def rebuild(cases,extra,file,dest,official=None):
    a=inputs(cases,extra)
    marks,qa=reference(file,official)
    z=a.merge(marks,how='left',on=KEY+['issue_type'],validate='1:1')
    assert z.pu.notna().all() and len(z)==8329
    z=score(z)
    assert z.valid_gap.sum()==z.fund.sum()
    assert z[['u','code','m']].duplicated().sum()==0
    # Match previously reported gain differences on the five bulletin dates.
    an=read(ROOT/'Institution/ANBIMA_day.csv')
    for tag,mask in [('all',z.tm>=0),('before17',z.tm<1020)]:
        b=z[mask&z.official5&(z.issue_type=='LTN')]
        o=an[an['sample']==tag].sort_values('u')
        p=b.groupby('u')[['gj','gc','ga','gh']].mean()
        assert list(p.index)==o.u.tolist()
        np.testing.assert_allclose(p.values,o[['gj','cross_only','applied','mark_gain']].values,atol=1e-7,rtol=0)
    print('All matched',len(z),z.u.nunique(),'fund overlap',z.fund.sum(),'largest fund difference',z.pugap.max(),flush=True)
    additional(z,dest)
    save(qa,dest/'Precision.csv')
    save(sensitivities(z),dest/'ByDate.csv')
    paths=[];loo=[];countrows=[];fund=[];channel=[]
    for k,b in panels(z):
        for stage in ['all','new']:
            paths.append(dict(panel=k,**path(b,stage)))
        for maturity in sorted(set(b.m)):
            d=b[b.m!=maturity]
            loo.append(dict(panel=k,maturity=maturity,n=len(d),dates=d.u.nunique(),**d.groupby('u')[['gj','ga','shift']].mean().mean().to_dict()))
        x=b[b.fund]
        if len(x):
            fund.append(dict(panel=k,n=len(x),dates=x.u.nunique(),max_gap=x.pugap.max(),median_gap=x.pugap.median(),**x.groupby('u')[['gj','ga','fundscore']].mean().mean().to_dict()))
        for sub,mask in [('all',b.fail),('new',b.lost),('old',b.pre)]:
            f=b[mask]
            channel.append(dict(panel=k,group=sub,n=len(f),switches=int(f.switch.sum()),large=int(f.large.sum()),median_dv=f.gapdv.median(),
                 changes=int(f['shift'].abs().gt(1.e-6).sum()),favours_adjustment=int(f['shift'].gt(1.e-6).sum()),
                 favours_baseline=int(f['shift'].lt(-1.e-6).sum()),median_change=f['shift'].abs().median(),
                 magnitude=b.assign(absdiff=b['shift'].abs().where(mask,0)).groupby('u').absdiff.mean().mean()))
        for n in [1,3,5]:
            for q in [0,10000,30000,50000,100000]:
                pass_= (b.kept_n>=n)&(b.remaining>=q)
                prior= (b.npost>=n)&(b.Q>=q)
                p=b.assign(vwap=np.where(pass_,b.gf,b.g0),daily=np.where(pass_,b.gf,b.gh))
                countrows.append(dict(panel=k,trades=n,units=q,failures=int((~pass_).sum()),new=int((prior&~pass_).sum()),
                     **p.groupby('u')[['vwap','daily']].mean().mean().to_dict()))
    for tag,tab in [('Paths',paths),('OmitMaturity',loo),('Overlap',fund),('Channels',channel),('Cutoffs',countrows)]:
        save(pd.DataFrame(tab),dest/(tag+'.csv'))
    c=restrict(z)
    rows=[]
    for col in ['panel','issue_type']:
        a=c.groupby([col,'window','u'])
        sums=a[['gj','ga','change','new','paired_j','paired_a']].mean()
        sums['n']=a.size()
        rows.append(sums.reset_index().rename(columns={col:'panel'}))
    save(pd.concat(rows,ignore_index=True),dest/'WindowDate.csv')
    print('Verified source-derived summaries.',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['cases','extra','source','output','official']:
        parser.add_argument('--'+name,type=Path,required=name!='official')
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Use a fresh output directory.')
    rebuild(args.cases,args.extra,args.source,args.output,args.official)
