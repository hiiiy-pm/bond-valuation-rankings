"""FRL empirical extensions. Use archived predictions, or pass freshly replicated prices.
Run python FRL.py --out PATH [--prices PATH]. See README.md for exact steps.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import accumulate
import sys
import numpy as np
import pandas as pd

from MeanRanges import whole, div
from itertools import combinations
from argparse import ArgumentParser
DATA = Path(__file__).resolve().parent / 'Data'
NAMES = ['Development','Transfer','Coupon']
PRICES=None
KEY = ["u","h","m"]

def read(name):
    return pd.read_csv(DATA/(name+".csv"), float_precision="round_trip")

def data(name):
    df = read(name)[KEY+["c","tm","dv"]]
    cal = read(name+"_Calibration")
    df = df.merge(cal, on=KEY, validate="1:1")
    assert len(df)==len(cal) and not df.duplicated(["u","m"]).any()
    if PRICES:
        fresh=pd.read_csv(PRICES/(name+'_Prices.csv'),float_precision="round_trip",low_memory=False)
        both=df.merge(fresh[KEY+['market','prior','y']],on=KEY,suffixes=('','_rep'),validate='1:1')
        assert len(both)==len(df)
        for x in ('market','prior','y'):
            assert np.allclose(both[x],both[x+'_rep'],rtol=0,atol=1e-6,equal_nan=True)
            both[x]=both[x+'_rep']
        df=both
    tape = read(name+"_Cash").query("part=='N' and ticks>0 and qty>0").sort_values(["second","ticks","qty"])
    books = {key: g[["second","qty","ticks"]].to_numpy(np.int64).T for key,g in tape.groupby(["u","m"])}
    return df[df.y.notna()].copy(), books

def compare_whole(items, threshold):
    # All inputs are integers in the same price-denominator units. Eligible items have positive score.
    # Sort by total score per record, preserving the source order in exact ties.
    items = sorted(items, key=lambda item: -item[1])
    totals = list(accumulate(i[1] for i in items))
    if not totals or totals[-1]<=threshold:
        return None
    k = next(i+1 for i,total in enumerate(totals) if total>threshold)
    greedy = sum(w for w,g in items[:k])
    # Independent cost-indexed dynamic program, removing dominated states.
    # At fixed volume only the largest total score is needed. A cheaper state with
    # equal or higher score dominates a more expensive one for every later subset.
    best = greedy
    options = {0:0}
    for w,g in items:
        merged = options.copy()
        for q,b in options.items():
            if q+w>=best:
                continue
            if b+g>threshold:
                best=q+w
            elif b+g>merged.get(q+w,-1):
                merged[q+w]=b+g
        maximum=-1
        options={}
        for cost in sorted(merged):
            if cost>=best:
                break
            if merged[cost]>maximum:
                options[cost]=maximum=merged[cost]
    # Cheapest strict crossing with exactly k tickets. For each prefix and
    # cardinality, bound the score still available by taking the largest remaining.
    # Remaining items are cheaper to search in descending score order.
    lex=greedy
    sums=[0]+totals
    def visit(i,left,vol,score):
        nonlocal lex
        if vol>=lex: return
        if not left:
            if score>threshold: lex=vol
            return
        if len(items)-i<left or score+sums[i+left]-sums[i]<=threshold: return
        w,g=items[i]
        visit(i+1,left-1,vol+w,score+g)
        j=i+1
        while j<len(items) and items[j]==items[i]: j+=1
        visit(j,left,vol,score)
    if best<greedy:visit(0,k,0,0)
    assert best<=lex<=greedy
    if len(items)<=12:
        # Check all combinations without any pruning.
        pairs=[(m,sum(a for a,b in u)) for m in range(1,len(items)+1)
               for u in combinations(items,m) if sum(b for a,b in u)>threshold]
        assert min(pairs)==(k,lex) and min(w for _,w in pairs)==best
    return k,greedy,lex,best

def run(name, supplied=None):
    df,books = data(name) if supplied is None else supplied
    # Direct sPRB on the paper's date-weighted MAE difference. One date is one additive case.
    gain = (abs(df.market-df.y)-abs(df.prior-df.y))*df.dv
    daily = gain.groupby(df.u).mean()
    sign = np.sign(daily.mean())
    ordered = (daily*sign).sort_values(ascending=False)
    k = 1+int(np.flatnonzero(ordered.cumsum()>ordered.sum()+1e-12)[0])
    assert k<len(ordered)
    daily_result = (len(ordered),daily.mean(),k,sign*ordered.iloc[k-1:].mean(),sign*ordered.iloc[k:].mean())
    valid=0
    dates=[]
    rows=[]
    for p in df.itertuples(index=False):
        seconds,qty,ticks=books[p.u,p.m]
        early = seconds<60*(p.tm+1)
        q,z=qty[~early],ticks[~early]
        r=(q>1000)&np.isin(z,ticks[early & (qty>1000)])
        dates.append(envelope(p,q,z,r))
        if not r.any() or r.all():
            continue
        Q=int(q.sum())
        R=int(q[r].sum())
        value=sum(int(w)*int(h) for w,h in zip(q,z))
        assert abs(R/Q-p.R)<1e-10 and abs((value/Q*1e-8-p.c)*1000-p.dv*p.y)<1e-5
        v,f,c,dv=map(lambda a:F(float(a)),(p.market,p.prior,p.c,p.dv))
        mid=(c+dv*(v+f)/2000)*10**8
        eps=dv*F(1,10**8)*10**5
        dist=F(value,Q)-mid
        if abs(v-f)<=F(1,10**8) or abs(dist)<=eps:
            continue
        valid+=1
        s=1 if dist>0 else -1
        for tau in (0,50):
            if abs(v-f)*dv<=tau or abs(dist)*2<=tau*10**5:
                continue
            # Shift the boundary by tau/2, plus the supplement's numerical tolerance.
            cut=mid-s*(tau*50000+eps)
            A,B=cut.numerator,cut.denominator
            threshold=s*(value*B-A*Q)
            items=[(int(w),int(w)*s*(int(h)*B-A)) for w,h in zip(q[r],z[r]) if s*(int(h)*B-A)>0]
            result=compare_whole(items,threshold)
            if result is None:
                continue
            n,g,l,b=result
            assert 0<b<=g<=R
            rows.append(dict(panel=name,day=p.u,mat=p.m,tau=tau,R=R,k=n,greedy=g,lex=l,best=b))
    return valid,rows,daily_result,pd.DataFrame(dates)

MODES={'original':('w',0),'half_div':('d',50),'half':('w',50),'retain':('w',101),'free':('w',100)}
def envelope(p,q,z,r):
    def gain(price):
        py=(price*1e-8-p.c)*1000
        return abs(py-p.market*p.dv)-abs(py-p.prior*p.dv)
    observed=(abs(p.y-p.market)-abs(p.y-p.prior))*p.dv
    o={'day':p.u,'mat':p.m,'observed':observed}
    if not r.any() or p.market==p.prior:
        for name in MODES:
            o[name+'_lo']=o[name+'_hi']=observed
    else:
        bounds={'w':whole(z,q,r),'d':div(z,q,r)}
        for name,(kind,cap) in MODES.items():
            a,b=[gain(x[cap]) for x in bounds[kind]]
            o[name+'_lo'],o[name+'_hi']=min(a,b),max(a,b)
    assert abs(o['original_lo']-observed)<1e-5
    for h in ['lo','hi']:
        sg=1 if h=='lo' else -1
        assert sg*(o['half_'+h]-o['half_div_'+h])>=-1e-5
        assert sg*(o['half_'+h]-o['retain_'+h])>=-1e-5
        assert sg*(o['retain_'+h]-o['free_'+h])>=-1e-5
    return o

def stress(name,frame):
    daily=frame.groupby('day').mean(numeric_only=True)
    sg=np.sign(daily.observed.mean())
    ans=[]
    path=[]
    for mode in MODES:
        lo,hi=daily[mode+'_lo'],daily[mode+'_hi']
        worst=(lo if sg>0 else -hi).sort_values(ascending=False,kind='stable')
        # Remove the dates that would still support the initial winner most strongly.
        floor=worst.to_numpy()[::-1].cumsum()[::-1]/np.arange(len(worst),0,-1)
        hit=np.where(floor < -1e-8)[0]
        k=hit[0] if hit.size else None
        ans.append(dict(panel=name,mode=mode,dates=len(daily),priced=len(frame),lower=lo.mean(),
                upper=hi.mean(),days_needed=k,at_k_minus_1=sg*floor[k-1] if k else np.nan,
                at_k=sg*floor[k] if k is not None else np.nan,
                deleted=','.join(worst.index[:k]) if k is not None else 'infeasible'))
        for j,b in enumerate(floor):
            path.append(dict(panel=name,mode=mode,k=j,signed_gap=b,day_at_rank=worst.index[j]))
        if k is not None:
            assert (sg*worst.iloc[k:].mean()>0)==(sg<0)
            if k:assert worst.iloc[k-1:].mean()>=-1e-8
    return ans,path

def generate(out):
    out.mkdir(parents=True,exist_ok=True)
    each=[];counts=[];joint=[];trace=[]
    for name in NAMES:
        n,cases,base,frame=run(name)
        print('Completed',name,n,len(cases),flush=True)
        frame.to_csv(out/(name+'_case_bounds.csv'),index=False)
        each.extend(cases)
        for tau in (0,50):
            selected=[c for c in cases if c['tau']==tau]
            for cap in (10,25,50,75,100):
                counts.append(dict(panel=name,eligible=n,margin=tau,cap=cap,
                 reversible=len(selected),all_needed=sum(c['R']==c['best'] for c in selected),
                 different=sum(c['greedy']!=c['best'] for c in selected),
                 different_lex=sum(c['lex']!=c['best'] for c in selected),
                 **{v:sum(c[v]*100<=cap*c['R'] for c in selected) for v in ['greedy','lex','best']}))
        a,b=stress(name,frame)
        assert a[0]['days_needed']==base[2]
        joint.extend(a)
        trace.extend(b)
    for tag,rows in [('tickets',each),('summary',counts),('joint',joint),('path',trace)]:
        pd.DataFrame(rows).to_csv(out/(tag+'.csv'),index=False)
    print(pd.DataFrame(counts).query("cap==50").to_string(index=False))
    print(pd.DataFrame(joint).drop(columns='deleted').to_string(index=False))

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--prices',type=Path)
    args=parser.parse_args()
    PRICES=args.prices
    generate(args.out)
