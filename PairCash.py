"""Build price pairs and common transaction targets without reading indicative prices."""
from PairInputs import *
from TimingTapes import bank_for,BASE,EXTRA
def frame(dest,cases):
    c=read(cases)
    c=c[(c.issue_type=='LTN')&(c.tm<960)&c.hour_y.notna()].copy()
    assert len(c[c.panel.isin(BASE)])==3246 and len(c)==4741
    preds=read(dest/'Predictions.csv')
    out=c[['u','m','panel','tm','code','c','dv','Q','passed','b','hour_y','V','F']].rename(columns={'V':'OrigV','F':'OrigF'})
    for kind in ['E','Age','L','E5','L5','Event','CE','CL']:
        target=('ClockFit' if kind[0]=='C' else 'EventFit')
        snap=preds[(preds.fit==target)&(preds.kind==kind[-1] if target=='ClockFit' else preds.kind==kind)]
        d=snap[['u','m','V','F','tm']].rename(columns={k:kind+k for k in ['V','F','tm']})
        out=out.merge(d,on=ID,how='left',validate='1:1')
    assert out[['EV','EF','LV','LF','AgeV','AgeF','E5V','L5V','CEV','CLV']].notna().all().all()
    return out
def calculate(dest,cases):
    a=frame(dest,cases)
    rows=[]
    for tag,g in a.groupby('panel',sort=False):
        bank=bank_for(tag)
        for p in g.itertuples(index=False):
            t,q,k=bank[p.u,p.m]
            mins=t//60
            v=(k*1.e-8-p.c)*1000
            def target(name,begin,end,screen,restore=None):
                use=(mins>=begin)&(mins<end)
                if not use.any():return
                assert not (use&(mins<begin)).any()
                eligible=use.copy()
                if screen is not None:
                    seen=k[(mins<screen)&(q>1000)]
                    eligible=use&~((q>1000)&np.isin(k,seen))
                    assert screen<=begin
                ok=eligible.sum()>=3 and q[eligible].sum()>=30000
                raw=np.average(v[use],weights=q[use])
                hit=np.average(v[eligible],weights=q[eligible]) if ok else raw
                if restore is not None and not ok:hit=rec[restore+'Raw']
                rec.update({name+'J':hit,name+'Raw':raw,name+'Fail':int(not ok),name+'N':use.sum(),name+'Q':q[use].sum()})
            rec=p._asdict()
            observed=(mins<885)
            between=(mins>=885)&(mins<915)
            prior30=(mins>=855)&(mins<885)
            rec.update(priorN=prior30.sum(),priorQ=q[prior30].sum(),ownN=observed.sum(),ownQ=q[observed].sum(),addedN=between.sum(),addedQ=q[between].sum(),
                       newLarge=((q>1000)&between).sum(),ageEarly=(885-mins[observed].max()) if observed.any() else np.nan,
                       oldJ=p.b if p.passed else p.hour_y,oldFail=int(not p.passed))
            target('early',900,960,885)
            target('late',915,960,915)
            target('short',915,960,885)
            target('none',915,960,None)
            target('all',915,1441,915)
            target('tight',905,960,905)
            if 'lateJ' in rec:target('mixed',915,1441,915,'late')
            if pd.notna(p.Eventtm):
                assert p.tm<900 and 900<p.Eventtm<960
                target('event',int(p.Eventtm)+1,960,int(p.Eventtm)+1)
            rows.append(rec)
    z=pd.DataFrame(rows)
    assert (z.earlyJ.notna()).all()
    h=z[z.lateJ.notna()]
    assert ((h.earlyFail<=h.shortFail)&(h.shortFail<=h.lateFail)).all()
    assert np.allclose(h.lateRaw,h.shortRaw)
    assert np.allclose(h.lateRaw,h.noneRaw)
    assert np.allclose(h.lateRaw[h.mixedFail==1],h.mixedJ[h.mixedFail==1])
    save(z,dest/'CashPairs.csv')
    print('Matched',len(h),'including supplemental panels',flush=True)
    print(h.groupby(['panel',h.tm>=900]).agg(n=('u','size'),fail=('lateFail','sum'),dates=('u','nunique')),flush=True)
    return z
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True)
    a=p.parse_args()
    calculate(a.out,a.cases)
