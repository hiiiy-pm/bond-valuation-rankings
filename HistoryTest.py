"""Independent-file validation and a broader 2024 LTN evaluation. All paths offline."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,argparse,hashlib,json
import pandas as pd
import numpy as np
from HistoryInputs import assemble,bills,HOME,FILES,KEY
from episodes import books,panel
from Run import load,features
from quoter import inputs
from price_model import save,read
import FRL
import Retention as R
from stats import draws

EPS=1.e-8

def sign(a):
    return np.where(np.abs(a)>EPS,np.sign(a),0.)

def fit_set(z,bank):
    d=z.reset_index(drop=True)
    x,_=features(d,bank)
    return pd.concat([x,panel(d,bank,'labels')],axis=1).dropna(subset=['y']).reset_index(drop=True)

def forecast(train,z,bank,name,dest):
    d=z.reset_index(drop=True)
    assert train.u.max()<d.u.min() and not d.duplicated(['u','m']).any()
    # The pricing code receives no post-origin transaction, missing flag or response.
    seen=d.drop(columns=['missing_pre_rows','missing_post_rows','orig'],errors='ignore')
    x,levels=features(seen,bank)
    p=inputs(train,x,levels)[KEY+['tm','prior_date','K','c','dv','market','prior']]
    assert np.isfinite(p[['market','prior']]).all().all()
    f=dest/(name+'_Quotes.csv')
    save(p,f)
    # Write the quotes before computing any test price.
    dig=hashlib.sha256(f.read_bytes()).hexdigest()
    labels=panel(d,bank,'labels')[['y','R']]
    p=pd.concat([p,labels,d[[i for i in ['missing_pre_rows','missing_post_rows','orig'] if i in d]]],axis=1)
    save(p,dest/(name+'_Valuations.csv'))
    print(name,len(train),'fit',len(p),'decisions',int(p.y.count()),'priced',dig[:12],flush=True)
    return p

def summarize(name,z,tag='main',weights=None,verify=False):
    a=R.matrix(z)
    if weights is not None:
        w=weights.astype(float)/np.sum(weights)
        a['w']=w
        a['daily']=lambda x: np.atleast_1d(w@x)
    row,(c,G,P)=R.key_stats(name,tag,a,verify=verify)
    for label,Q in [('gate',G),('partial',P)]:
        curve=Q.mean(1)
        row[label+'_flip']=int((sign(curve)*sign(row['raw'])<0).any())
        row[label+'_matched']=int(row[label+'_flip'] and sign(row['full'])*sign(row['raw'])>0)
    s=np.sign(row['raw'])
    row.update(first=z.u.min(),last=z.u.max(),maturities=z.m.nunique(),strict_mix=int((a['mix']&(abs(a['raw'])>1e-6)).sum()),
               any_restoration_lead=a['w']@np.minimum(s*a['raw'],s*a['full']),
               mae_v=a['w']@abs(a['y']-a['v']),mae_f=a['w']@abs(a['y']-a['f']))
    assert abs(row['mae_v']-row['mae_f']-row['raw'])<1e-6
    return row,a,c,G,P

def evaluate(name,all_obs,bk,main,record,extra=True):
    d=all_obs[all_obs.y.notna()].copy().reset_index(drop=True)
    z=R.transactions(name,d,bk,1000)
    s,a,c,G,P=summarize(name,z,verify=True)
    s['decisions']=len(all_obs)
    main.append(s)
    print(name,'Summary:',{k:round(float(s[k]),4) for k in ['raw','full','gate10','partial10','gate_low','gate_high','partial_low','partial_high','any_restoration_lead']},flush=True)
    record['Intervals']+=R.bands(name,a,c,G,P)
    record['Paths']+=[dict(panel=name,floor=pt,gate=g,partial=p) for pt,g,p in zip(c,G.mean(axis=1),P.mean(axis=1))]
    for key,M in [('fallback',G),('partial',P)]:
        curve=M.mean(1)
        if (np.abs(curve)<EPS).any(): raise ArithmeticError('Inspect exact ties in '+name)
        record['Crossings']+=R.events_for(name,key,c,curve)
    raw=a['raw']
    for ch in R.FLOORS:
        for k,y in zip(['fallback','partial'],a['policy'](ch)):
            flip=(y*raw<0)&(abs(raw)>1.e-6)&(abs(y)>1.e-6)
            record['Floors'].append(dict(panel=name,floor=ch,rule=k,mean=a['w']@y,flips=flip.sum(),to_v=(flip&(y<0)).sum(),
                                      to_f=(flip&(y>0)).sum(),flips_change=a['w']@(flip*(y-raw)),other_change=a['w']@((~flip)*(y-raw))))
    dd=pd.DataFrame({'raw':a['daily'](raw),'gate':a['daily'](a['policy'](.10)[0]),'partial':a['daily'](a['policy'](.10)[1])})
    loo=(dd.sum()-dd)/(len(dd)-1)
    for day,t in zip(sorted(z.u.unique()),loo.itertuples(index=False)):
        record['OmitDate'].append(dict(panel=name,day=day,**t._asdict()))
    for m in sorted(z.m.unique()):
        record['Checks'].append(summarize(name,z[z.m!=m],'omit_'+m)[0])
    for w,wt in [('equal_issue_days',np.ones(len(z))),('volume',z.Q.to_numpy())]:
        record['Checks'].append(summarize(name,z,w,wt)[0])
    if 'missing_pre_rows' in z:
        record['Checks'].append(summarize(name,z[(z.missing_pre_rows+z.missing_post_rows)==0],'complete')[0])
    if extra:
        for k in [500,2000,5000]:
            record['Checks'].append(summarize(name,R.transactions(name,d,bk,k),'cutoff_'+str(k))[0])
        for t,m in [('h1',z.u.str[5:7]<='06'),('h2',z.u.str[5:7]>'06')]:
            if m.sum()>=40 and not m.all():record['Checks'].append(summarize(name,z[m],t)[0])
    return s

def run(where,stages):
    dest=where
    dest.mkdir(parents=True,exist_ok=True)
    items=[];main=[];record={n:[] for n in ['Paths','Crossings','Checks','Intervals','Floors','OmitDate']}
    if 'bills' in stages:
        z,cash=bills()
        a=load('Training')
        train=fit_set(a[a.panel=='train23'],books(load('train23_Cash')))
        assert len(train)==1656
        bk=books(cash)
        p=forecast(train,z,bk,'Bills24',dest)
        ext=p[p.orig==1].reset_index(drop=True)
        ref=load('Transfer_Calibration')
        assert np.array_equal(ref[KEY],ext[KEY])
        for k in ['market','prior','y','R']:
            np.testing.assert_allclose(ref[k],ext[k],equal_nan=True,rtol=1e-8,atol=1e-7,err_msg=k)
        evaluate('Extension24',ext,bk,main,record)
        evaluate('Other24',p[p.orig==0],bk,main,record)
        evaluate('AllBills24',p,bk,main,record)
        items.extend([('AllBills24',p,bk),('Extension24',ext,bk),('Other24',p[p.orig==0],bk)])
        d,db=FRL.data('Development')
        for y in [2025,2026]:
            x=d[d.u.str.startswith(str(y))].copy()
            s=evaluate('Development'+str(y)[-2:],x,db,main,record,False)
            s['decisions']=load('Development').u.str.startswith(str(y)).sum()
        d,db=FRL.data('Coupon')
        d=d.merge(FRL.read('Coupon_Disclosure'),on=KEY,validate='1:1')
        s=evaluate('Coupons26',d,db,main,record,False)
        s['decisions']=len(load('Coupon'))
    if 'early' in stages or 'annual' in stages:
        early,cash=assemble(FILES/'NTNF_2023',dest/'Reconcile23.csv')
        b23=books(cash)
        prior=early.u<'2023-07'
        train=fit_set(early[prior],b23)
        if 'early' in stages:
            test=forecast(train,early[~prior],b23,'Coupons23H2',dest)
            evaluate('Coupons23H2',test,b23,main,record)
            items.append(('Coupons23H2',test,b23))
        if 'annual' in stages:
            all23=fit_set(early,b23)
            new,cash=assemble(FILES/'NTNF_2024',dest/'Reconcile24.csv')
            bk=books(cash)
            primary=forecast(all23,new,bk,'Coupons24',dest)
            fixed=forecast(train,new,bk,'Fixed24',dest)
            evaluate('Coupons24',primary,bk,main,record)
            items.append(('Coupons24',primary,bk))
            evaluate('Fixed24',fixed,bk,main,record)
    from Aggregation import analyze
    analyze(dest,items)
    record['Summary']=main
    for k,rows in record.items():
        df=pd.DataFrame(rows) if rows else pd.DataFrame(columns=['panel','rule','threshold','left','right','gain_left','gain_right'])
        save(df,dest/(k+'.csv'))
    print('Done',stages,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stages',nargs='+',choices=['early','annual','bills'],default=['early','annual','bills'])
    a=p.parse_args()
    if not __debug__ or a.out.resolve().is_relative_to(HOME):raise ValueError('Use assertions and a separate output folder')
    run(a.out,a.stages)
