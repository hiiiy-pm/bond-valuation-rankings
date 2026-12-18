"""Rebuild prefix-only predictors at two fixed cutoffs on the same LTN issue-days."""
import os
from DataFiles import Folder
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse,hashlib,json,io
from types import SimpleNamespace
import numpy as np
import pandas as pd
from HistoryInputs import bill_tapes,observable,make_history,bills,FILES,CORE
from Run import load,book
from episodes import panel,books,EMPTY
from price_model import save,read
ROOT=Path(__file__).resolve().parent
P=ROOT/'Paired'
ID=['u','m']
META=['u','h','m','tm','prior_date','K','c','dv','panel']
CUTOFF={'E':884,'L':914,'Age':914,'E5':894,'L5':904}
GROUPS=['train23','train24','train25','AllBills24','Development']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def context(name):
    if name=='AllBills24':
        return read(FILES/'LTN_Roster.csv'),read(FILES/'LTN_Register.csv')[CORE]
    src={'train23':'start','train24':'build','train25':'audit'}.get(name,name)
    ledger=read(P/'Provenance.csv').set_index('name')
    with Folder(P/'Contexts') as f:
        def get(label):
            fname=src+'_'+label+'.csv'
            stream=f.read(fname)
            assert hashlib.sha256(stream).hexdigest()==ledger.loc[fname,'sha256']
            return read(io.BytesIO(stream))
        return get('roster'),get('tape')

def inputs(tag):
    if tag=='AllBills24':
        a,b=bills()
        return a,books(b)
    if tag=='Development':return load(tag),book(tag)
    a=load('Training')
    return a[a.panel==tag].reset_index(drop=True),book(tag)
def tasks(df,bank,tag):
    for row in df.itertuples(index=False):
        yield row,'Orig',int(row.tm),int(row.h)
        if tag!='train24' or row.u.startswith('2024'):
            for tag1,tm in CUTOFF.items():
                if tag1 not in ['L','E'] and (tag=='train24' or (tag=='train23' and row.u<'2023-07-01')):continue
                yield row,tag1,tm,720 if tm<900 else 900
        if row.tm<900 and tag!='train24':
            t,q,k=bank.get((row.u,row.m),EMPTY)
            nxt=t[(t//60>900)&(t//60<960)]
            if len(nxt):yield row,'Event',int(nxt.min()//60),900

def compute(df,bank,tag,stage):
    roster,reg=context(stage)
    assert (reg.lag==0).all()
    reg=reg[reg.ticks>0]
    tapes=bill_tapes(roster,reg)
    own={k:tuple(a[n].to_numpy() for n in ['minute','qty','ticks']) for k,a in reg[reg.part=='N'].groupby(ID)}
    flags={k:(a.minute.to_numpy(),a.qty.to_numpy()) for k,a in reg[reg.part=='F'].groupby(ID)}
    assert not df.duplicated(ID).any()
    roster=roster.set_index(ID)
    rows=[]
    for (u,m),g in df.groupby(ID,sort=False):
        t,q,k=bank.get((u,m),EMPTY)
        a0=own.get((u,m),EMPTY)
        assert sorted(zip(t//60,q,k))==sorted(zip(*a0)),(stage,u,m,'trade discrepancy')
    for row,kind,tm,h in tasks(df,bank,tag):
        key=(row.u,row.m)
        t,m,k,q,z,fwd,blend=tapes[row.u]
        stop=884 if kind=='Age' else tm
        mask=(t<stop)|((t==stop)&(m==row.m)&(~fwd))
        # The age-only replay advances the clock with the same visible records as E.
        prefix=tuple(v[mask] for v in (t,m,k,q,z,fwd,blend))
        assert prefix[0].max(initial=0)<=stop
        at,qty,ticks=own.get(key,EMPTY)
        a=at<=stop
        b=a&(at==tm)
        ft,fq=flags.get(key,(EMPTY[0],EMPTY[1]))
        def px(mask):
            return ((sum(int(n)*int(k) for n,k in zip(qty[mask],ticks[mask]))/qty[mask].sum())*1.e-8-row.c)*1000 if mask.any() else np.nan
        A=round(np.exp(row.amount))
        # Hq, total contracts and the volume-weighted previous trade time
        # refer to prior-day contracts. Undo elapsed minutes before resetting the clock.
        origin=SimpleNamespace(u=row.u,m=row.m,h=h,tm=tm,t=row.prior_date,K=row.K,A=A,
             c=row.c,dv=row.dv,Q=round(np.expm1(row.cap)),D=row.off*row.dv,
             Hq=row.hhi,age=np.exp(row.lagC)-row.tm+tm,nn=qty[a].sum(),qn=qty[b].sum(),
             q=qty[b].sum()+fq[(ft==tm)&(ft<=stop)].sum(),RN0=px(a),zn=px(b))
        assert origin.t<origin.u and origin.age>0
        rec=dict(u=row.u,h=h,m=row.m,tm=tm,prior_date=row.prior_date,K=row.K,c=row.c,dv=row.dv,panel=tag)
        rec.update(observable(prefix,origin,'main'))
        rec.update(kind=kind,source=stage,orig_tm=row.tm,orig_h=row.h,cutoff=stop)
        rows.append(rec)
    raw=pd.DataFrame(rows)
    old=raw[raw.kind=='Orig'].reset_index(drop=True)
    assert np.array_equal(df[ID],old[ID])
    mem=[]
    for kind,g in raw.groupby('kind',sort=False):
        if kind=='Age':continue
        m=make_history(g[['u','h','m','tm']],tapes)
        m['kind']=kind
        mem.append(m)
        if kind=='L' and (raw.kind=='Age').any():
            m1=m.copy();m1['kind']='Age';mem.append(m1)
    raw=raw.merge(pd.concat(mem,ignore_index=True),on=['u','h','m','kind'],how='left',validate='1:1')
    assert raw.history.notna().all()
    old=raw[raw.kind=='Orig'].reset_index(drop=True)
    cols=list(df.columns)
    for names in [cols[cols.index('quick'):cols.index('amount')+1],cols[cols.index('history'):cols.index('pastrecords20')+1]]:
        diff=(old[names].values-df[names].values)
        if np.nanmax(abs(diff))>1.e-5:
            i,j=np.unravel_index(np.nanargmax(abs(diff)),diff.shape)
            raise AssertionError((stage,df.iloc[i].u,df.iloc[i].m,names[j],old.iloc[i][names[j]],df.iloc[i][names[j]],int((abs(diff)>1.e-5).any(axis=1).sum())))
    return raw

def run(dest,groups):
    dest.mkdir(exist_ok=True,parents=True)
    assert digest(P/'Plan.md')==json.loads((P/'Record.json').read_text('utf8'))['plan']
    for tag in groups:
        df,bank=inputs(tag)
        pieces=[]
        for stage,g in df.groupby('panel',sort=False):
            b=compute(g.reset_index(drop=True),bank,tag,stage)
            print('predictors',tag,stage,len(g),len(b),flush=True)
            pieces.append(b)
        z=pd.concat(pieces,ignore_index=True)
        preds=load('Training').columns.tolist()
        meta=['kind','source','orig_tm','orig_h','cutoff']
        assert all(k in z for k in preds)
        z=z[preds+meta].copy()
        # Episode features read own cash only. Truncate in advance, including the frozen tape.
        stats=[]
        for kind,sub in z.groupby('kind',sort=False):
            cap={(v.u,v.m):(v.cutoff+1)*60 for v in sub.itertuples()}
            prefix={k:tuple(t[arr[0]<cap[k]] for t in arr) for k,arr in bank.items() if k in cap}
            a=panel(sub,prefix,'features')
            a.index=sub.index
            stats.append(a)
        full=pd.concat([z,pd.concat(stats).sort_index()],axis=1)
        assert not full.isna().any().any()
        save(full,dest/(tag+'_Inputs.csv'))
        print('prefix ready',tag,len(z),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--groups',nargs='+',default=GROUPS)
    args=p.parse_args()
    run(args.out,args.groups)
