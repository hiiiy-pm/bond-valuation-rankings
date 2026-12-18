"""Common residual-volume policies. Reconstruct the observed targets and all breakpoints.

The quotes are fixed within every experiment. In relative BRL per 1,000 the same
day-specific centering constant is subtracted from each price and both marks.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import FRL
from stats import draws

CUTS = (500, 1000, 2000, 5000)
FLOORS = [0., .01, .05, .10, .25, .50, .75, 1.]


def transactions(name, d, books, cutoff):
    rows = []
    for p in d.itertuples(index=False):
        t, q, z = books[p.u, p.m]
        pre = (t // 60 <= p.tm)
        seen = z[pre & (q > cutoff)]
        q, z = q[~pre], z[~pre]
        rec = (q > cutoff) & np.isin(z, seen)
        total = int(q.sum())
        left = int(q[~rec].sum())
        def avg(mask):
            j = sum(int(w) * int(a) for w, a in zip(q[mask], z[mask]))
            return (j/int(q[mask].sum())*1e-8 - p.c)*1000
        y = avg(q > 0)
        assert abs(p.dv*p.y-y) < 1e-5
        if cutoff == 1000:
            assert abs(p.R - (1-left/total)) < 1e-9
        a = avg(rec) if rec.any() else y
        b = avg(~rec) if left else y
        assert abs((a*(total-left)+b*left)/total-y) < 1e-5
        rows.append((total,left,left/total,a,b,y,int(rec.sum()),len(q)))
    aux = pd.DataFrame(rows, columns=['Q','remaining','hshare','A','B','raw','nrec','npost'])
    return pd.concat([d.reset_index(drop=True),aux], axis=1)


def matrix(z, alt='prior', base='market'):
    u, ix, sizes = np.unique(z.u.to_numpy(), return_inverse=True, return_counts=True)
    h,a,b,y = (z[col].to_numpy() for col in ['hshare','A','B','raw'])
    v,f = (z[col].to_numpy()*z.dv.to_numpy() for col in [base,alt])
    mix = (h>0)&(h<1)
    def loss(Y):
        return np.abs(Y-v) - np.abs(Y-f)
    raw,full = loss(y),loss(b)
    # A complete absence of nonrecurring volume always triggers the original price.
    assert np.allclose(full[~mix],raw[~mix],rtol=0,atol=1e-6)
    daily = lambda x: np.bincount(ix,weights=x,minlength=len(u))/sizes
    w = 1./(len(u)*sizes[ix])
    assert abs(w.sum()-1)<1e-12
    def policy(c):
        gate = np.where(h>=c,full,raw)
        if c == 0:
            partial = full
        else:
            partial = loss(np.where(mix & (h<c),a+(h/c)*(b-a),b))
        return gate,partial
    # For a positive floor above h, partial is affine in 1/c until a price
    # crosses a mark. All extrema are attained at a boundary or a crossing.
    events = [0.,1.,*h[mix]]
    for x in [f,v]:
        c = np.divide(h*(b-a),x-a,out=np.zeros_like(h),where=x!=a)
        events.extend(c[mix & (c>h) & (c<1)])
    knots = np.unique(events)
    assert knots[0] == 0 and knots[-1] == 1
    return dict(d=z,n=len(z),days=len(u),h=h,a=a,b=b,y=y,v=v,f=f,raw=raw,
                full=full,mix=mix,w=w,daily=daily,policy=policy,knots=knots)


def paths(obj, verify=False):
    c = obj['knots']
    d = obj['daily']
    policy = obj['policy']
    g, p = zip(*(tuple(d(x) for x in policy(value)) for value in c))
    g,p = np.array(g),np.array(p)
    if verify:
        # A rational midpoint in 1/c must recover the mean of adjacent
        # partial values. The fallback policy is constant on (l,r].
        for j,(l,r) in enumerate(zip(c,c[1:])):
            if (r-l)<1e-12: continue
            t = 2*l*r/(l+r) if l else r/2
            left,right = policy(t)
            assert np.max(abs(d(left)-g[j+1])) < 2e-5
            assert np.max(abs(d(right)-(p[j]+p[j+1])/2)) < 2e-5
        for value in FLOORS[1:]:
            # Recompute partial-rule prices from the retained quantities.
            s=obj['d']
            keep = np.maximum(s.Q.to_numpy()*value-s.remaining.to_numpy(),0.)
            cost = s.remaining.to_numpy()*obj['b'] + keep*obj['a']
            z = cost/(s.remaining.to_numpy()+keep)
            assert max(abs((abs(z-obj['v'])-abs(z-obj['f']))-policy(value)[1]))<2e-5
    return c,g,p


def key_stats(name, tag, obj, cap=0.10, verify=False):
    c, G, P = paths(obj,verify)
    g,p = G.mean(1),P.mean(1)
    gt,pt = (obj['w']@v for v in obj['policy'](cap))
    raw = obj['w']@obj['raw']
    assert abs(g[-1]-raw) < 1e-6 and abs(p[-1]-raw) < 1e-6
    stats = dict(panel=name,check=tag,observations=obj['n'],dates=obj['days'],
                 raw=raw,full=g[0],gate10=gt,partial10=pt,gate_low=g.min(),
                 gate_high=g.max(),partial_low=p.min(),partial_high=p.max(),
                 c_min_partial=c[p.argmin()],c_max_partial=c[p.argmax()])
    return stats,(c,G,P)


def events_for(name,mode,c,m):
    # Fallback applies if h >= c. Immediately to the right of h the issue
    # reverts. For the continuous rule solve the linear equation in 1/c.
    rows=[]
    for j in np.flatnonzero(np.signbit(m[:-1])!=np.signbit(m[1:])):
        l,r=c[j:j+2]
        a,b=m[j:j+2]
        if mode=='fallback':
            point=l
        else:
            assert l>0
            point=1/(1/l + (-a/(b-a))*(1/r-1/l))
        rows.append(dict(panel=name,rule=mode,threshold=point,left=l,right=r,
                         gain_left=a,gain_right=b))
    return rows


def certified(obj,epsilon=0.000025):
    # Common fractional downweighting at the same rate for every recurring
    # unit across the panel. Monotonicity is per issue-day, not for the mean.
    mask=obj['mix']
    y,h,b,w,v,f = (obj[k][mask] for k in ['y','h','b','w','v','f'])
    fixed = obj['raw'][~mask]@obj['w'][~mask]
    def g(t):
        z=y+(b-y)*(t*h/(1-t+t*h))
        return (abs(z-v)-abs(z-f))*w
    base,tail=g(0),g(1)
    hi=max(base.sum(),tail.sum())
    lo=min(base.sum(),tail.sum())
    intervals=[(0.,1.,base,tail)]
    n=2
    while intervals:
        l,r,a,b0=intervals.pop()
        if np.minimum(a,b0).sum()>=lo-epsilon and np.maximum(a,b0).sum()<=hi+epsilon:
            continue
        x=(l+r)/2
        assert l<x<r
        mid=g(x)
        hi=max(hi,mid.sum())
        lo=min(lo,mid.sum())
        intervals.extend([(l,x,a,mid),(x,r,mid,b0)])
        n+=1
    return dict(common_lower=lo+fixed-epsilon,common_upper=hi+fixed+epsilon,
                evaluations=n,slack=epsilon)

def bands(name, obj, c, G, P):
    # One vector per active date. The sup norm over both policies is attained
    # at precomputed knots for any resampling of the paired daily vectors.
    n=obj['days']
    raw=G[-1]
    gate,partial = (obj['daily'](x) for x in obj['policy'](.10))
    rows=[]
    for k in [5,10,20]:
        ids=draws(n,k)
        data=[('raw',raw),('fallback10',gate),('partial10',partial),
              ('change10',gate-raw),('difference10',gate-partial)]
        for tag,vec in data:
            lower,upper=np.quantile(vec[ids].mean(1),[.025,.975])
            rows.append(dict(panel=name,block=k,object=tag,mean=vec.mean(),
                             low=lower,high=upper,halfwidth=np.nan))
        if k==10:
            counts=np.zeros((len(ids),n),np.int32)
            np.add.at(counts,(np.arange(len(ids))[:,None],ids),1)
            W=(counts-1.)/n
            for title,values in [('level',np.vstack([G,P])),
                                 ('change',np.vstack([G,P])-raw)]:
                sup=np.zeros(len(ids))
                for start in range(0,len(values),96):
                    sup=np.maximum(sup, np.max(np.abs(W@values[start:start+96].T),axis=1))
                halfwidth=np.quantile(sup,.95)
                rows.append(dict(panel=name,block=k,object='uniform_'+title,mean=np.nan,
                                 low=np.nan,high=np.nan,halfwidth=halfwidth))
    return rows


def analyze(dest):
    st=[]; prof=[]; breaks=[]; tests=[]; decisions=[]; regular=[]; bandsout=[]
    for name in FRL.NAMES:
        d,books=FRL.data(name)
        if name!='Development':
            disc=FRL.read('Disclosure' if name=='Transfer' else 'Coupon_Disclosure')
            d=d.merge(disc,on=FRL.KEY,validate='1:1')
        for cutoff in CUTS:
            z=transactions(name,d,books,cutoff)
            if cutoff!=1000:
                tests.append(key_stats(name,'cutoff_'+str(cutoff),matrix(z))[0])
            else:
                core=z
        z=core
        A=matrix(z)
        stats,(c,G,P)=key_stats(name,'main',A,verify=True)
        stats.update(certified(A))
        st.append(stats)
        print(name,stats,flush=True)
        for mode,m in zip(['fallback','partial'],[G.mean(1),P.mean(1)]):
            breaks+=events_for(name,mode,c,m)
        prof.extend(dict(panel=name,c=x,gate=a,partial=b) for x,a,b in zip(c,G.mean(1),P.mean(1)))
        raw=A['raw']
        for x in FLOORS:
            for tag,p in zip(['fallback','partial'],A['policy'](x)):
                flip = (p*raw<0) & (abs(p)>1e-6) & (abs(raw)>1e-6)
                regular.append(dict(panel=name,c=x,rule=tag,mean=A['w']@p,flips=flip.sum(),
                          margin50=(flip & (abs(p)>50) & (abs(raw)>50)).sum(),
                          to_baseline=(flip & (p<0)).sum(),to_adjusted=(flip & (p>0)).sum(),
                          change_flip=A['w']@(flip*(p-raw)),change_other=A['w']@((~flip)*(p-raw))))
        zz=z[['u','m','Q','remaining','nrec','npost','hshare']].copy()
        zz['panel']=name
        zz['weight']=A['w']
        zz['gain']=raw
        zz['full']=A['full']
        zz['gate10'],zz['partial10']=A['policy'](.10)
        zz['change']=A['w']*(zz.gate10-raw)
        zz['common_case']=(zz.remaining>0)&(zz.remaining<zz.Q)
        decisions.append(zz)
        bandsout+=bands(name,A,c,G,P)
        tests.append(key_stats(name,'main',A)[0])
        for m in sorted(z.m.unique()):
            tests.append(key_stats(name,'omit_'+m,matrix(z[z.m!=m].copy()))[0])
        for tag,sub,alt in [('simple',z[z.simple.notna()].copy(),'simple'),('calibrated',z,'complex')]:
            tests.append(key_stats(name,tag,matrix(sub,alt))[0])
        for tag,weights in [('issue_days',np.ones(len(z))),('volume',z.Q.to_numpy())]:
            weights=weights/weights.sum()
            row=dict(panel=name,check=tag,observations=A['n'],dates=A['days'],raw=weights@raw,
                     full=weights@A['full'],gate10=weights@zz.gate10.to_numpy(),
                     partial10=weights@zz.partial10.to_numpy())
            tests.append(row)
        if name!='Development':
            sub=z[(z.missing_pre_rows==0)&(z.missing_post_rows==0)]
            tests.append(key_stats(name,'complete',matrix(sub))[0])
        if name=='Transfer':
            tests.append(key_stats(name,'both_new',matrix(z[z.both_new==1] if 'both_new' in z
                  else z.merge(FRL.read('Transfer')[FRL.KEY+['both_new']],on=FRL.KEY,validate='1:1').query('both_new==1')))[0])
    out={'retention_summary':pd.DataFrame(st),'retention_path':pd.DataFrame(prof),
         'retention_crossings':pd.DataFrame(breaks),'retention_floors':pd.DataFrame(regular),
         'retention_checks':pd.DataFrame(tests),'retention_intervals':pd.DataFrame(bandsout),
         'retention_cases':pd.concat(decisions,ignore_index=True)}
    dest.mkdir(exist_ok=True,parents=True)
    for label,t in out.items():
        t.to_csv(dest/(label+'.csv'),index=False,float_format='%.15g')
    print(out['retention_crossings'].to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prices',type=Path)
    opt=p.parse_args()
    FRL.PRICES=opt.prices
    analyze(opt.out)
