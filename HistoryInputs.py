"""Public 950199 archives. Reconciliation and construction for the 2023-24 exercise.
The calculation is offline. Inputs are Selic reports and earlier bulletins in History.
The clock matches the original NTN-F design. The Dec 2023 change in the forward
holiday calendar is handled by freezing each previous day schedule for its one-day roll.
"""
from pathlib import Path
from DataFiles import Folder
from collections import Counter,defaultdict,deque
from datetime import date,timedelta
from dateutil.easter import easter
from typing import NamedTuple
from decimal import Decimal
from functools import lru_cache
from math import exp,log,nan,sqrt
from scipy.optimize import brentq
from types import SimpleNamespace
import csv,io,zipfile,gzip,json,hashlib
import pandas as pd
import numpy as np

HOME=Path(__file__).resolve().parent
FILES=HOME/'History'
HOURS=(600,720,900,1020)
CODE={'NTNF':'950199'}
TICK=100000000
CORE=['u','m','part','lag','minute','qty','ticks']
KEY=['u','h','m']
CUT=date(2023,12,26)
COUPON=round(1000*(sqrt(1.10)-1.),5)
def sha(b):return hashlib.sha256(b).hexdigest()
def holidays(y,modern):
    days=[(1,1),(4,21),(5,1),(9,7),(10,12),(11,2),(11,15),(12,25)]
    if modern:days.append((11,20))
    return {date(y,m,d) for m,d in days}|{easter(y)+timedelta(days=i) for i in (-48,-47,-2,60)}

def isday(t,modern=None):
    return t.weekday()<5 and t not in holidays(t.year,t>=CUT if modern is None else modern)

def shift(t,k):
    step=timedelta(days=1 if k>=0 else -1)
    for _ in range(abs(k)):
        t+=step
        while not isday(t):t+=step
    return t

def index_calendar(modern):
    d=date(2001,1,1);end=date(2052,1,1);n=0;out={}
    while d<=end:
        out[d]=n
        n+=int(isday(d,modern))
        d+=timedelta(days=1)
    return out

def br(text):
    d,m,y=text.strip().split('/')
    return date(int(y),int(m),int(d))

CAL=[index_calendar(b) for b in [False,True]]
def term(u,m,asof=None):
    t=CAL[(asof or u)>=CUT]
    return t[m]-t[u]

def decoded(payload):
    raw=payload.decode('utf-8-sig')
    return list(csv.reader(io.StringIO(raw),delimiter=';'))

def verify_bytes(b,u,m):
    assert len(b)>40 and b.startswith((b'\xef\xbb\xbf//1',b'//1'))
    v=decoded(b)
    header=v[0]
    if m is None:
        assert len(header)>=30 and v[1][0]=='//2' and v[2][0]=='//3'
        assert 'pu médio' in header[8] and 'pu médio' in header[21] and 'contratad' in header[25]
        assert any(t[0]=='3' for t in v)
    else:
        assert len(header)==11 and 'oriunda' in header[10] and 'operação' in header[9]
        assert v[1][0]=='//2' and any(t[0]=='2' for t in v)
        assert all(x[1]=='100000' and br(x[2])==m for x in v if x[0]=='1')
    return len(v)

def units(x,base=1):
    x=x.strip().replace('.','').replace(',','.')
    if x in ('','-'):return None
    z=Decimal(x)*base
    assert z==int(z)
    return int(z)

def count(x):return units(x,1) or 0

def real(x):
    t=units(x,TICK)
    return t/TICK if t is not None else nan

class Trade(NamedTuple):
    minute:int
    quantity:int
    px:int|None
    group:str
    basis:int|None
    day:int
    finance:int|None

def groups(tape):
    out={k:[] for k in ['S','F','N','C','D']}
    for x in tape:
        out[x.group].append(x)
        if x.group!='C':out['S'].append(x)
        if x.group!='F':out['D'].append(x)
    return out

def amounts(tape):
    useful=[x for x in tape if x.px is not None]
    n=len(tape);volume=sum(t.quantity for t in tape)
    q=sum(t.quantity for t in useful)
    cents=sum(t.px*t.quantity for t in useful)
    lo=min((x.px for x in useful),default=None)
    hi=max((x.px for x in useful),default=None)
    finance=sum(t.finance or 0 for t in useful)
    warnings_amount=sum(t.finance!=t.px*t.quantity//1000000 for t in useful)
    price=finance*1000000//q if q else None
    return dict(amount=finance/100.,micro_div=price/TICK if q else nan,raw6=(cents//(q*100))*100/TICK if q else nan,
                near6=((cents+50*q)//(q*100))*100/TICK if q else nan,clamped=max(lo,price)/TICK if q else nan,
                flat=(lo if lo==hi else price)/TICK if q else nan,
                tick_finance_issues=warnings_amount,n=n,volume=volume,nbroker=n-len(useful),broker=volume-q,h=len(useful),q=q,
                low=lo/TICK if q else nan,high=hi/TICK if q else nan,avg=cents/q/TICK if q else nan,
                old_day=sum(x.day!=0 for x in tape),early=sum(t.quantity for t in useful if t.minute<10*60))

def differences(a,b,prefix='',epsilon=1.01e-6):
    r={}
    for k in ['n','volume','nbroker','broker']:
        r[k+'_diff']=a[k]-b[k]
    for k in ['avg','low','high']:
        v,w=a[k],b[k]
        if (pd.isna(v) or v==0) and (pd.isna(w) or w==0):r[k+'_error']=0.
        elif pd.isna(v) or pd.isna(w):r[k+'_error']=nan
        else:r[k+'_error']=v-w
    r['counts']=all(r[k+'_diff']==0 for k in ['n','volume','nbroker','broker'])
    r['prices']=all(abs(r[k+'_error'])<=epsilon for k in ['avg','low','high'])
    r['same']=r['counts'] and r['prices']
    return {prefix+k:v for k,v in r.items()}

def verify_ops(blob,u,m,asset='NTNF'):
    assert len(blob)>40 and blob.startswith((b'\xef\xbb\xbf//1',b'//1'))
    v=decoded(blob);h=v[0]
    assert len(h)==11 and 'oriunda' in h[10] and 'operação' in h[9]
    assert v[1][0]=='//2' and any(t[0]=='2' for t in v)
    assert all(x[1].strip()==CODE[asset] and br(x[2])==m for x in v if x[0]=='1')
    return len(v)

def operations(blob,u,m,asset):
    verify_ops(blob,u,m,asset)
    tape=[]
    for row in decoded(blob):
        if row[0]!='1':continue
        x=count(row[4]);p=units(row[5],TICK);rate=units(row[7],10000)
        broker=row[8]=='S'
        assert row[8] in ['N','S'] and row[10] in ['N','S']
        assert x>0 and (p is None)==broker
        assert rate is None or p is not None
        if row[9]=='OPERACAO_A_TERMO':
            assert row[10]=='N'
            tag='C'
        else:
            assert row[9]=='OPERACAO_DEFINITIVA'
            tag='F' if row[10]=='S' else 'N'
        r,t=row[3].split(' ')
        hr,mn=t.split(':')[:2]
        tape.append(Trade(60*int(hr)+int(mn),x,p,tag,rate,(br(r)-u).days,units(row[6],100)))
    return tape

@lru_cache(maxsize=30000)
def flows(t,m,asset):
    n=term(t,m)
    assert n>0 and asset in ['LTN','NTNF']
    if asset=='LTN':return ((n,1000.),)
    assert m.day==1 and m.month in [1,7],m
    data=[]
    for y in range(t.year,m.year+1):
        for mon in [1,7]:
            s=date(y,mon,1)
            if s>m:continue
            k=term(t,s)
            if k>0:data.append((k,COUPON+1000.*(s==m)))
    assert data[-1][0]==n and data[-1][1]>1000
    assert all(a[0]<b[0] for a,b in zip(data,data[1:]))
    return tuple(data)

def present(schedule,y):
    return sum(a*exp(-y*(k/252.)) for k,a in schedule)

def risk(schedule,y):
    return sum(a*exp(-y*(k/252.))*k/2520. for k,a in schedule)

def invert(schedule,p):
    assert p>0 and min(k for k,v in schedule)>0
    if len(schedule)==1:
        k,a=schedule[0]
        return log(a/p)*252./k
    return brentq(lambda y:present(schedule,y)-p,-3.,5000.,xtol=1.e-14)

def half(day):return (int(str(day)[5:7])>6)+1

def daily_stats(u,data):
    asset='NTNF'
    assert verify_bytes(data,u,None)
    code=CODE[asset]
    rows=[i for i in decoded(data) if i[0]=='1' and i[1].strip()==code]
    cap=4390 if asset=='NTNF' else 1100
    stats={}
    for r in rows:
        assert r[3].strip()==('NTN-F' if asset=='NTNF' else 'LTN')
        m=br(r[2])
        if not 85<=(m-u).days<=cap:continue
        if len(r)==29:
            if not any(i.strip() for i in r[4:16]):r.insert(4,'')
            elif not any(i.strip() for i in r[17:]):r.append('')
            else:raise ValueError(('layout',u,m))
        if len(r)==28 and all(not i for i in r[4:]):r+=['','']
        assert len(r)==30 and m not in stats,(u,m,len(r))
        stats[m]={}
        for k,j in [('S',4),('C',17)]:
            t=r[j:j+13]
            stats[m][k]=dict(n=count(t[8]),nbroker=count(t[9]),volume=count(t[10]),
                broker=count(t[11]),avg=real(t[4]),low=real(t[2]),high=real(t[6]),amount=real(t[12]))
    return stats

def book(panel,reg,prev,start):
    # Prefix matches require the complete multiset, including duplicated price and quantity tuples.
    raw=reg[(reg.part!='C')&(reg.ticks>0)].sort_values('minute',kind='stable')
    bank={k:list(zip(a.minute,a.qty,a.ticks,a.part)) for k,a in raw.groupby(['u','m'])}
    rows=[]
    for x in panel[panel.u>=start].itertuples():
        day=date.fromisoformat(x.u)
        if day.strftime('%m-%d') in ['12-24','12-31'] or day==easter(day.year)-timedelta(days=46):continue
        if not x.qC:continue
        agreements=prev[x.t,x.m]
        lots=Counter((r.quantity,r.px) for r in agreements)
        registrations=bank.get((x.u,x.m),[])
        for h in HOURS:
            flags=Counter((q,p) for t,q,p,f in registrations if t<h and f=='F')
            if lots-flags:continue
            minute=next((t for t,_,_,_ in registrations if t>=h),None)
            if minute is None:break
            def price(ticket):
                volume=sum(r[1] for r in ticket)
                amount=sum(r[1]*r[2] for r in ticket)
                return volume,(amount/volume*1e-8-x.pC)*1000 if volume else np.nan
            nn,rn=price([z for z in registrations if z[0]<=minute and z[3]=='N'])
            batch,_=price([z for z in registrations if z[0]==minute])
            qn,zn=price([z for z in registrations if z[0]==minute and z[3]=='N'])
            rolled=x.roll
            Hq=sum((r.quantity/x.qC)**2 for r in agreements)
            age=(day-date.fromisoformat(x.t)).days*1440+minute-sum(r.quantity*r.minute for r in agreements)/x.qC
            assert age>0 and batch>0
            rows.append(dict(u=x.u,h=h,m=x.m,t=x.t,tm=minute,K=x.K,A=x.qC,c=x.pC,D=(rolled-x.pC)*1000.,
                             Q=x.qS,Hq=Hq,age=age,dv=x.dv,q=batch,nn=nn,RN0=rn,qn=qn,zn=zn))
            break
    b=pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)
    assert not b.duplicated(['u','m']).any()
    return b

def back(u,m,p):
    now=flows(u,m,'NTNF')
    plus=tuple((k-1,v) for k,v in now)
    assert plus[0][0]>0
    assert tuple((k-1,v) for k,v in now)==plus
    y=invert(plus,p)
    assert abs(present(plus,y)-p)<1.e-8
    return present(now,y)

def local_tapes(panel,reg):
    t=panel.copy()
    t['ref']=t.pC.fillna(t.roll)
    t['diff']=(t.roll-t.ref)*1000/t.dv
    raw=reg[(reg.ticks>0)&(reg.part!='F')].merge(t,on=['u','m'],validate='m:1')
    raw=raw.sort_values(['u','minute','m'],kind='stable')
    raw['fwd']=raw.part.eq('C')
    px=raw.ticks.to_numpy()*1.e-8
    px[raw.fwd]=[back(date.fromisoformat(u),date.fromisoformat(m),q*1.e-8)
                 for u,m,q in raw.loc[raw.fwd,['u','m','ticks']].itertuples(index=False,name=None)]
    raw['chg']=(px-raw.ref)*1000/raw.dv
    raw['blend']=1000/(1000+raw.qC)*raw['diff']
    cols=['minute','m','K','qty','chg','fwd','blend']
    return {u:tuple(g[k].to_numpy() for k in cols) for u,g in raw.groupby('u')}

def summary(items):
    q=sum(r.quantity for r in items)
    price=sum(r.quantity*r.px for r in items)/(q*100000000) if q else np.nan
    return q,price

def make_features(a,tapes):
    records=[]
    for row in a.itertuples():
        t,m,_,_,_,fwd,_=tapes[row.u]
        # No same-minute peers, current forward, or after-decision trades are passed.
        mask=(t<row.tm)|((t==row.tm)&(m==row.m)&(~fwd))
        inp=tuple(v[mask] for v in tapes[row.u])
        records.append(observable(inp,row,'main'))
    return pd.concat((a[KEY],pd.DataFrame(records)),axis=1)

def make_history(a,tapes):
    history=defaultdict(lambda:deque(maxlen=20));rows=[]
    tasks={u:list(d.itertuples()) for u,d in a.groupby('u')}
    for u in sorted(tapes):
        for b in tasks.get(u,[]):
            x=[]
            for day,time,qty,price in history[b.m]:
                assert day<u
                keep=time>b.tm
                n=qty[keep]
                z0=price[keep]
                if not len(n):
                    x.append([0,0,0,0,0,0,0,0,0,0]);continue
                small=n<=1000;large=~small;mic=n[small].sum()
                x.append([1,large.any(),small.any(),mic/n.sum(),np.log1p(n.sum()),
                       np.log1p(n[large].sum()),np.log1p(mic),np.clip(n@z0/n.sum(),-40,40),
                       (z0>12).sum(),len(n)])
            v=np.array(x) if x else np.zeros((1,10))
            row=dict(u=b.u,h=b.h,m=b.m,history=len(x))
            for lag in [5,20]:
                p=v[-lag:];tot=max(1,p[:,0].sum())
                m0=p.mean(axis=0);m0[3]=p[:,3].sum()/tot;m0[7]=p[:,7].sum()/tot
                for key,val in zip('trade block odd ratio amount Bqty Sqty shift positive records'.split(),m0):
                    row['past'+key+str(lag)]=val
            rows.append(row)
        t,m,k,q,z,c,_=tapes[u]
        for issue in np.unique(m):
            take=(m==issue)&~c
            history[issue].append((u,t[take],q[take],z[take]))
    out=a[KEY].merge(pd.DataFrame(rows),on=KEY,validate='1:1')
    assert len(out)==len(a) and not out.isna().any().any()
    return out

def loc(dt,meas,weight):
    # Robust local linear fit with small ridge priors on level and slope.
    v=0.;b=0.
    for scale in [18.,7.,5.]:
        q=weight/np.hypot(1.,(meas-v-b*dt)/scale)
        r=q*dt
        A=q.sum()+.3;B=r.sum();C=r@dt+1.6
        D=q@meas;E=r@meas
        v,b=(C*D-B*E)/(A*C-B*B),(A*E-B*D)/(A*C-B*B)
    return v,b,np.log(A),np.sqrt(q@np.minimum((meas-v-dt*b)**2,225)/A)

def observable(tape,r,mode):
    t,m,k,q,z,f,blend=tape
    use=(t<r.tm)|((t==r.tm)&(m==r.m)&(~f))
    if mode=='own':use&=m==r.m
    if mode=='spot':use&=~f
    t,m,k,q,z,f,blend=[x[use] for x in tape]
    own=m==r.m;now=t==r.tm
    assert (t[~own]<r.tm).all() and not f[now].any()
    assert q[now].sum()==r.qn
    assert q[own&~f].sum()==r.nn
    assert np.isfinite(z).all()
    age=r.tm-t
    dist=(k-r.K)/235.
    micro=q<=1000
    if mode=='noA':
        # no prior matched size used, even in the peer centers
        blend=np.zeros(len(z))
    corr=0. if mode=='noA' else 1000/(1000+r.A)*r.D/r.dv
    meas=z-blend
    rel=np.minimum(1.,(q/12000.)**.67)*np.where(micro,.065,1.)*(1+.25*f)
    common=np.exp(-abs(dist))
    a=rel*common*(1.+own)
    val={}
    for label,lag,wt in [('quick',20.,a),('smooth',85.,a),('cross',50.,rel*common*~own)]:
        l,b,w,e=loc(dist,meas,wt*np.exp(-age/lag))
        val[label]=l+corr;val[label+'Slope']=b;val[label+'W']=w;val[label+'Disp']=e
    local=val['quick']*.55+val['smooth']*.45
    w=rel*own*np.exp(-age/60)
    near=(w@z+.8*local)/(.8+w.sum())
    recent=own&f&~micro
    last=np.median(z[recent&(age==age[recent][-1])]) if recent.any() else local
    hot=np.exp(-age[recent][-1]/75) if recent.any() else 0.
    val.update(local=local,near=near,last=last,hot=hot,center=.5*local+.25*near+.25*(last*hot+local*(1-hot)),
               previous=0. if mode=='noA' else corr)

    # Keep micro trades separate, as they can have different price levels.
    for label,mask in [('tiny',own&micro&~f),('big',own&~micro&~f),
                       ('ownC',own&f),('otherN',~own&micro&~f),('otherB',~own&~micro&~f),('otherC',~own&f)]:
        x=meas[mask]+corr
        v=q[mask];time=age[mask]
        weights=np.minimum(1.,(v/1000.)**.4)*np.exp(-time/80)
        total=weights.sum()
        val[label+'Count']=np.log1p(len(x))
        val[label+'Qty']=np.log1p(float(v.sum()))
        val[label+'Age']=np.log1p(time[-1] if len(time) else 1000)
        val[label+'Flow']=np.log1p((time<45).sum())
        val[label+'Price']=(weights@x+local*.01)/(total+.01)
        val[label+'Med']=np.median(x) if len(x) else local
        val[label+'Last']=np.median(x[time==time[-1]]) if len(x) else local
        val[label+'Plus']=np.log1p((x>local+12).sum())
        val[label+'Minus']=np.log1p((x<local-12).sum())
    event=r.zn/r.dv if r.qn else 0.
    curr=r.RN0/r.dv if r.nn else 0.
    g=r.D/r.dv
    val.update(tenor=r.K,minute=r.tm,wait=r.tm-r.h,cut=r.h,cap=np.log1p(r.Q),batch=np.log1p(r.qn),
        total=np.log1p(r.nn),prevN=np.log1p(r.nn-r.qn),hhi=r.Hq,lagC=np.log(r.age),
        flagBatch=np.log1p(r.q-r.qn),event=event,current=curr,eventErr=event-local,
        off=g,gap=abs(g),lo=np.minimum(0,g),hi=np.maximum(0,g),dv01=r.dv,
        priorDay=(pd.Timestamp(r.u)-pd.Timestamp(r.t)).days,
        batchPartial=np.log1p(r.qn)/(1+np.log1p(r.nn)),
        distLow=local-min(0,g),distHigh=local-max(0,g),
        dTiny=val['tinyPrice']-local,dbig=val['bigPrice']-local,ownBias=near-local,
        dMarket=val['cross']-corr,rawLast=val['bigLast']-val['bigPrice'])
    if mode!='noA':val.update(amount=np.log(r.A))
    assert np.isfinite(list(val.values())).all()
    return val

def bill_tapes(panel,reg):
    t=panel.copy()
    t['roll']=1000.*(t.p/1000.)**(t.K/(t.K+1))
    t['ref']=t.pC.fillna(t.roll)
    t['diff']=(t.roll-t.ref)*1000/t.dv
    raw=reg[(reg.ticks>0)&(reg.part!='F')].merge(t,on=['u','m'],validate='m:1')
    raw=raw.sort_values(['u','minute','m'],kind='stable')
    px=raw.ticks.to_numpy()*1.e-8
    raw['fwd']=raw.part.eq('C')
    raw['chg']=(np.where(raw.fwd,1000*(px/1000)**(raw.K/(raw.K-1)),px)-raw.ref)*1000/raw.dv
    raw['blend']=1000/(1000+raw.qC)*raw['diff']
    cols=['minute','m','K','qty','chg','fwd','blend']
    return {u:tuple(g[k].to_numpy() for k in cols) for u,g in raw.groupby('u')}

def inventory(archive):
    with Folder(archive) as z:
        ledger=pd.read_csv(io.BytesIO(z.read("files.csv")),dtype=str,keep_default_na=False)
        assert set(ledger.entry)==set(z.namelist())-{'files.csv'}
        assert ledger.entry.is_unique and ledger.url.is_unique
        tapes={};register={};checks=[];dates=[]
        for row in ledger.itertuples():
            data=z.read(row.entry)
            assert sha(data)==row.sha256
            day=date.fromisoformat(row.day); assert isday(day)
            if row.maturity=='':
                dates.append(day)
                for mat,info in daily_stats(day,data).items():
                    register[day,mat]=info
                continue
            mat=date.fromisoformat(row.maturity)
            parts=operations(data,day,mat,'NTNF')
            raw=[s for s in decoded(data) if s[0]=='1']
            assert len(raw)==len(parts) and all(t.day==0 for t in parts)
            secs=[int(row[3].split(':')[-1]) for row in raw]
            assert all(0<=v<60 for v in secs)
            tapes[day,mat]=list(zip(parts,secs))
        assert set(tapes)==set(register)
        for (day,mat),tape in sorted(tapes.items()):
            grp=groups([t for t,s in tape])
            for name in ['S','C']:
                vals=amounts(grp[name])
                matches=differences(dict(vals,avg=vals['flat']),register[day,mat][name],epsilon=1e-9)
                assert matches['counts'],(day,mat,name)
                checks.append(dict(day=day,maturity=mat,part=name,rows=vals['n'],qty=vals['volume'],
                                   broker_rows=vals['nbroker'],**matches))
        return sorted(dates),tapes,pd.DataFrame(checks)

def assemble(archive,check_to=None):
    days,tapes,checks=inventory(archive)
    if check_to is not None:checks.to_csv(check_to,index=False)
    ids=defaultdict(list)
    for d,m in sorted(tapes):ids[d].append(m)
    prev={};prior=[];rows=[]
    for t in days:
        u=shift(t,1)
        if u not in ids or half(u)!=half(t) or half(shift(u,1))!=half(u):continue
        for m in ids[t]:
            known=[a for a,s in tapes[t,m] if a.px is not None and a.px>0]
            contracts=[v for v in known if v.group=='C']
            qC,pC=summary(contracts)
            qS,p=summary([v for v in known if v.group!='C'])
            if not qS:continue
            now=flows(t,m,'NTNF'); after=tuple((k-1,a) for k,a in now if k>1)
            if len(now)!=len(after) or not after: continue
            cy=invert(now,p)
            dv=risk(now,cy)
            assert dv>0 and abs(present(now,cy)-p)<1e-7
            k=term(t,m);assert k>2
            prev[str(t),str(m)]=contracts
            prior.append((str(t),str(m),str(u),k,k-1,p,qS,pC,qC,dv,present(after,cy)))
            for a,s in tapes.get((u,m),[]):
                rows.append((str(u),str(m),a.group,a.day,a.minute,a.quantity,a.px or -1,60*a.minute+s))
    panel=pd.DataFrame(prior,columns=['t','m','u','k','K','p','qS','pC','qC','dv','roll'])
    reg=pd.DataFrame(rows,columns=CORE+['second'])
    assert not panel.duplicated(['u','m']).any()
    origins=book(panel,reg[CORE],prev,str(min(days)))
    tapes=local_tapes(panel,reg[CORE])
    main=make_features(origins,tapes)
    halves=origins.u.apply(half)
    mem=pd.concat([make_history(origins[halves==h],{day:t for day,t in tapes.items() if half(day)==h})
                  for h in sorted(halves.unique())],ignore_index=True)
    return bundle(origins,main,mem,reg,'NTNF'+str(days[0].year))

def bundle(origins,main,mem,reg,tag):
    assert np.array_equal(origins[KEY],main[KEY]) and np.array_equal(origins[KEY],mem[KEY])
    assert main.shape[1]==104 and mem.shape[1]==24
    inp=pd.concat([origins[KEY+['tm','t','K','c','dv']].rename(columns={'t':'prior_date'}),
                   main.drop(columns=KEY),mem.drop(columns=KEY)],axis=1)
    inp['panel']=tag
    a=reg[reg.part=='N'].merge(inp[['u','m','tm']],on=['u','m'],validate='m:1')
    hidden=a.ticks<=0
    a['missing_pre_rows']=(hidden&(a.minute<=a.tm)).astype(int)
    a['missing_post_rows']=(hidden&(a.minute>a.tm)).astype(int)
    disc=a.groupby(['u','m'])[['missing_pre_rows','missing_post_rows']].sum()
    inp=inp.merge(disc,how='left',on=['u','m'],validate='1:1').fillna(0)
    cash=a.loc[~hidden,['u','m','part','second','qty','ticks']].reset_index(drop=True)
    return inp,cash


"""Archived 2024 LTN context. Score every previously available roster issue with the same pre-2024 fit."""
def bills():
    panel=pd.read_csv(FILES/'LTN_Roster.csv',float_precision='round_trip')
    reg=pd.read_csv(FILES/'LTN_Register.csv')
    deals=pd.read_csv(FILES/'LTN_Contracts.csv')
    prev=defaultdict(list)
    for t,m,mn,w,px in deals.itertuples(index=False,name=None):
        prev[t,m].append(Trade(mn,w,px,'C',None,0,None))
    panel['roll']=1000.*(panel.p/1000.)**(panel.K/(panel.K+1))
    a=panel[panel.u.str.startswith('2024')].copy()
    for row in a.itertuples():
        qty,p=summary(prev[row.t,row.m])
        assert qty==row.qC and (not qty or abs(p-row.pC)<1e-8)
    origins=book(a,reg[CORE],prev,'2024-01-01')
    tapes=bill_tapes(panel,reg[CORE])
    inp,cash=bundle(origins,make_features(origins,tapes),make_history(origins,tapes),reg,'AllBills24')
    ref=pd.read_csv(HOME/'Data/Transfer.csv',float_precision='round_trip')
    check=ref[KEY].merge(inp,on=KEY,validate='1:1')
    assert len(check)==len(ref)
    cols=[c for c in check if c in ref and c!='panel']
    pd.testing.assert_frame_equal(ref[cols],check[cols],check_dtype=False,atol=1.e-8,rtol=1.e-9)
    inp['orig']=pd.MultiIndex.from_frame(inp[KEY]).isin(pd.MultiIndex.from_frame(ref[KEY])).astype(int)
    return inp,cash
