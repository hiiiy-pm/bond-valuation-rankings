"""Rebuild the registration windows before reading any indicative price."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import argparse, json, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from HistoryTest import forecast,fit_set
from Run import load, book
from InstitutionInputs import official
from HistoryInputs import decoded,units,TICK,count
from DailySource import BASE,ROOT,KEY,sha
from price_model import read,save
import FRL
WINDOWS=dict(hour=(900,960),early=(900,930),late=(930,960),quarter=(945,960),
             five=(955,960),next=(960,990),di=(970,980),next60=(960,1020),last=(900,960))
EXTRA=['Bills23H2','OtherBills25']
def bank_for(name):
    if name.startswith('Development'): return FRL.data('Development')[1]
    if name=='Coupons26': return FRL.data('Coupon')[1]
    if name=='AllBills24': return official('LTN',2024)[0]
    if name in EXTRA:return book('train23' if name==EXTRA[0] else 'train25')
    return official('NTNF',2023 if name=='Coupons23H2' else 2025 if name=='Coupons25' else 2024)[0]

def check(row,src,b):
    p=src/row.filename
    assert sha(p)==row.sha256
    name,u,m=p.stem.split('_')
    raw=[]
    for a in decoded(p.read_bytes()):
        if a[0]!='1' or a[9]!='OPERACAO_DEFINITIVA' or a[10]!='N' or a[8]!='N': continue
        t=datetime.strptime(a[3],'%d/%m/%Y %H:%M:%S')
        assert str(t.date())==u and str(datetime.strptime(a[2],'%d/%m/%Y').date())==m
        k=units(a[5],TICK)
        if k is not None:raw.append((t.hour*3600+t.minute*60+t.second,count(a[4]),k))
    old=sorted(zip(*b[u,m]))
    return dict(filename=p.name,day=u,panel=name,tickets=len(raw),archived=len(old),
                hour=sum(54000<=v[0]<57600 for v in raw),same=sorted(raw)==old)

def extra_panels(dest,base):
    d=load('Training')
    a=d[d.panel=='train23']
    b=book('train23')
    for name in EXTRA:
        if name==EXTRA[0]:
            train=fit_set(a[a.u<'2023-07-01'],b)
            test=a[a.u>='2023-07-01']
        else:
            train=pd.concat([fit_set(a,b),fit_set(d[d.panel=='train24'],book('train24'))],ignore_index=True)
            test=d[d.panel=='train25']
        test=test.merge(base[base.issue_type=='LTN'][['u','m']].assign(matched=True),on=['u','m'],how='left',validate='1:1')
        test=test.loc[test.matched.isna()].drop(columns='matched')
        print(name,'last fit',train.u.max(),'first decision',test.u.min(),flush=True)
        a1=forecast(train,test,bank_for(name),name,dest).dropna(subset=['y']).copy()
        a1['V']=a1.market*a1.dv
        a1['F']=a1.prior*a1.dv
        a1['code']=100000
        a1['issue_type']='LTN'
        a1['panel']=name
        a1['raw']=a1.y*a1.dv
        yield a1

def make(z,name,b):
    rows=[]
    for p in z.itertuples():
        t,q,k=b[p.u,p.m]
        later=t//60>p.tm
        rec=(q>1000)&np.isin(k,k[(~later)&(q>1000)])
        keep=later&~rec
        assert later.any()
        def px(mask):
            return (np.average(k[mask]*1.e-8,weights=q[mask])-p.c)*1000 if mask.any() else np.nan
        y=px(later)
        pass0=keep.sum()>=3 and q[keep].sum()>=30000
        assert abs(p.raw-y)<1.e-5,(name,p.u,p.raw,y)
        if name in BASE:
            assert later.sum()==p.npost and q[keep].sum()==p.remaining and q[later].sum()==p.Q
            assert bool(pass0)==p.after
        row={key:getattr(p,key) for key in ['panel','u','m','tm','code','issue_type','c','dv','V','F']}
        row.update(y=y,b=px(keep) if pass0 else y,n=later.sum(),Q=q[later].sum(),passed=pass0)
        for tag,(lo,hi) in WINDOWS.items():
            mask=later&(t>=lo*60)&(t<hi*60)
            if not mask.any():continue
            if tag=='last':mask=mask&(t==max(t[mask]))
            ok=mask&keep
            yes=ok.sum()>=3 and q[ok].sum()>=30000
            v=(k[mask]*1.e-8-p.c)*1000
            w=px(mask)
            items=dict(y=w,b=px(ok) if yes else w,n=mask.sum(),q=q[mask].sum(),
                       kept=ok.sum(),rem=q[ok].sum(),low=min(v),high=max(v))
            row.update({tag+'_'+key:val for key,val in items.items()})
        rows.append(row)
    return pd.DataFrame(rows)

def run(dest,cases,extra,fresh):
    assert sha(ROOT/'Timing/Plan.md')==json.loads((ROOT/'Timing/Record.json').read_text())['plan']
    dest.mkdir(exist_ok=True,parents=True)
    base=pd.concat([read(cases),read(extra)],ignore_index=True)
    assert len(base)==8329 and not base.duplicated(KEY).any()
    audited=[];parts=[]
    ledger=read(ROOT/'Timing/BCB.csv')
    for name in BASE:
        b=bank_for(name)
        if fresh:
            for row in ledger[ledger.filename.str.startswith(name+'_')].itertuples():
                audited.append(check(row,fresh,b))
        z=base[base.panel==name]
        parts.append(make(z,name,b))
        print(name,len(z),flush=True)
    if fresh:
        audit=pd.DataFrame(audited)
        print(audit.groupby('panel')[['tickets','archived','hour','same']].sum(),flush=True)
        save(audit,dest/'RawChecks.csv')
        assert audit.same.all() and len(audit)==70
    for z in extra_panels(dest,base):
        parts.append(make(z,z.panel.iloc[0],bank_for(z.panel.iloc[0])))
    full=pd.concat(parts,ignore_index=True)
    assert not full.duplicated(KEY).any()
    save(full,dest/'ClockCases.csv')
    print('Tapes',len(full),'priced decisions',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',type=Path,default=ROOT/'Reported/Institution/Cases.csv')
    p.add_argument('--extra',type=Path,default=ROOT/'Reported/Daily/Supplement.csv')
    p.add_argument('--fresh',type=Path)
    a=p.parse_args()
    run(a.out,a.cases,a.extra,a.fresh)
