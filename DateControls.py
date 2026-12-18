"""Temporal concentration and random-omission diagnostics on all panel dates."""
from pathlib import Path
import itertools
import argparse
import numpy as np
import pandas as pd

def stress(out):
    modes=['original','half_div','half','retain','free']
    analytic=pd.read_csv(out/'joint.csv')
    summaries=[]
    for i,name in enumerate(['Development','Transfer','Coupon']):
        p=pd.read_csv(out/(name+'_case_bounds.csv'),float_precision='round_trip')
        by=p.groupby('day').mean(numeric_only=True).sort_index()
        n=len(by)
        positive=by.observed.mean()>0
        suffix='_lo' if positive else '_hi'
        scores=np.stack([by[m+suffix].to_numpy() for m in modes],axis=1)*(1 if positive else -1)
        S=scores.sum(axis=0)
        # Non-wrapping blocks of consecutive active dates. Include k=0.
        prefix=np.concatenate((np.zeros((1,len(modes))),scores.cumsum(axis=0)))
        minimum=np.array([n]*len(modes));starts=['']*len(modes)
        for k in range(n):
            removed=prefix[k:]-prefix[:n+1-k]
            flips=(S-removed)/(n-k)<-1e-8
            for j in np.flatnonzero((minimum==n)&np.any(flips,axis=0)):
                minimum[j]=k
                if k:starts[j]=by.index[np.flatnonzero(flips[:,j])[0]]
        # Uniform selection without replacement within each trial. Same dates for all modes.
        rng=np.random.default_rng(20261218+i)
        hits=np.zeros(len(modes),dtype=int)
        b=n//10
        for rep in range(100):
            ids=np.argpartition(rng.random((1000,n)),b-1,axis=1)[:,:b]
            hits+=np.sum((S-scores[ids].sum(axis=1))/(n-b)<-1e-8,axis=0)
        for j,m in enumerate(modes):
            a=analytic.loc[(analytic.panel==name)&(analytic['mode']==m)].iloc[0]
            assert minimum[j]>=a.days_needed
            if a.days_needed>b:assert hits[j]==0
            # Cross-check the sorted-date expression against explicit enumeration
            # on the transfer panel for zero, one or two removed dates.
            if name=='Transfer':
                x=scores[:,j]
                checks=[x.sum(),np.min(x.sum()-x),min(x.sum()-a-b0 for a,b0 in itertools.combinations(x,2))]
                assert next(k for k,z in enumerate(checks) if z<0)==a.days_needed
            summaries.append(dict(panel=name,mode=m,dates=n,targeted=a.days_needed,
              block=minimum[j] if minimum[j]<n else np.nan,example_start=starts[j],
              random_k=b,repetitions=100000,random_flips=hits[j],random_pct=hits[j]/1000))
    pd.DataFrame(summaries).to_csv(out/'date_controls.csv',index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    stress(ap.parse_args().out)
