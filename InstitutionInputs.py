"""Prepare a fixed issue-day panel for institution-based tests. Offline inputs only."""
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
from price_model import read,save
from HistoryInputs import inventory,FILES
from episodes import books
from Retention import transactions
import FRL

def official(asset,year):
    if asset=='LTN':
        table=read(FILES/'LTN_Register.csv')
        table=table[(table.part!='C')&table.u.str.startswith('2024')]
        assert table.lag.eq(0).all()
        a=table.groupby(['u','m']).qty.agg(['size','sum']).reset_index()
        a.columns=['u','m','session_n','session_q']
        return books(table),a
    _,tapes,totals=inventory(FILES/f'NTNF_{year}')
    assert totals.same.all()
    a=totals.loc[totals.part=='S',['day','maturity','rows','qty']].copy()
    a.columns=['u','m','session_n','session_q']
    a[['u','m']]=a[['u','m']].astype(str)
    rows=[(str(u),str(m),t.group,t.minute*60+s,t.quantity,t.px) for (u,m),tr in tapes.items() for t,s in tr if t.group=='N' and t.px is not None]
    return books(pd.DataFrame(rows,columns=['u','m','part','second','qty','ticks'])),a

def cases(name,d,b):
    z=transactions(name,d[d.y.notna()].reset_index(drop=True),b,1000)
    rows=[]
    for p in z.itertuples(index=False):
        t,q,k=b[p.u,p.m]
        pre=t//60<=p.tm
        seen=k[pre&(q>1000)]
        later=~pre
        rec=(q>1000)&np.isin(k,seen)
        assert q[later].sum()==p.Q and q[later&~rec].sum()==p.remaining
        row=dict(priced_n=len(t),priced_q=q.sum(),kept_n=int((later&~rec).sum()),ticket_seconds=len(set(t[later&~rec])),pre_seconds=len(set(t[later])))
        row['group_keep']=len(set(zip(t[later&~rec],k[later&~rec])))
        row['group_raw']=len(set(zip(t[later],k[later])))
        if p.tm<960:
            for key,take in [('narrow',later&(t>=16*3600)&(t<17*3600)),('wide',later&(t<17*3600))]:
                for tag,subset in [('_all',take),('_kept',take&~rec)]:
                    row[key+tag+'_n']=int(subset.sum())
                    row[key+tag+'_q']=int(q[subset].sum())
                    if subset.any():
                        row[key+tag]=(np.average(k[subset]*1.e-8,weights=q[subset])-p.c)*1000
        rows.append(row)
    z=pd.concat([z.reset_index(drop=True),pd.DataFrame(rows)],axis=1)
    assert (z.kept_n==z.npost-z.nrec).all()
    z['V']=z.market*z.dv
    z['F']=z.prior*z.dv
    z['issue_type']='LTN' if name in ['AllBills24','Development'] else 'NTNF'
    z['panel']=name
    z['code']=np.where(z.issue_type=='LTN',100000,950199)
    z['years']=(pd.to_datetime(z.m)-pd.to_datetime(z.u)).dt.days/365.25
    keys=['panel','u','m','tm','years','issue_type','code','c','dv','V','F','Q','remaining','hshare','A','B','raw','npost','nrec','orig','session_n','session_q']
    for key in ['orig','session_n','session_q']:
        if key not in z:z[key]=np.nan
    return z[keys+list(pd.DataFrame(rows).columns)]

def prepare(home,out):
    frames=[]
    for name,asset,yr in [('AllBills24','LTN',2024),('Coupons24','NTNF',2024),('Coupons23H2','NTNF',2023)]:
        b,session=official(asset,yr)
        fname='Bills24' if asset=='LTN' else name
        d=read(home/(fname+'_Valuations.csv'))
        d=d.merge(session,on=['u','m'],how='left',validate='1:1')
        assert d.session_n.notna().all()
        a=cases(name,d,b)
        assert (a.session_n>=a.priced_n).all() and (a.session_q>=a.priced_q).all()
        frames.append(a)
    for name in ['Development','Coupon']:
        d,b=FRL.data(name)
        a=cases(name,d,b)
        if name=='Development':
            a['panel']='Development'+a.u.str[2:4]
        else:a['panel']='Coupons26'
        frames.append(a)
    z=pd.concat(frames,ignore_index=True)
    assert not z.duplicated(['code','u','m']).any()
    assert z.dv.gt(0).all()
    print(z.groupby('panel').size().to_dict(),flush=True)
    z=z.merge(read(FILES.parent/'Institution'/'CVM_medians.csv'),on=['code','u','m'],how='left',validate='1:1')
    save(z,out/'Inputs.csv')
    h=read(home/'Summary.csv').set_index('panel')
    for key,d in z.groupby('panel'):
        assert len(d)==h.loc[key,'observations']
        g=abs(d.raw-d.V)-abs(d.raw-d.F)
        assert abs(g.groupby(d.u).mean().mean()-h.loc[key,'raw'])<1.e-6
    return z

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--history',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    prepare(args.history,args.out)
