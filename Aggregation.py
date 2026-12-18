"""Exploratory aggregation analysis. Same fixed prices, two ways to average dates."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from price_model import read,save
from episodes import books
from HistoryInputs import assemble,bills
from Retention import matrix,transactions,paths,bands
from stats import draws
import argparse

def region(obj,name):
    c,G,P=paths(obj)
    n=obj['d'].groupby('u').size().to_numpy()
    out=[];stats=[];flags=[]
    assert len(n)==G.shape[1]
    for label,q in [('fallback',G),('partial',P)]:
        daily=q.mean(1)
        per=q@(n/n.sum())
        s=np.sign(daily[-1])
        assert np.allclose(per,daily+((q-daily[:,None])@(n-n.mean())/len(n))/n.mean(),rtol=1e-9,atol=1e-9)
        assert np.all(abs(np.r_[daily[[0,-1]],per[[0,-1]]])>1e-8)
        orient=s if (np.sign(np.r_[daily[[0,-1]],per[[0,-1]]])==s).all() else 0
        # When both endpoints have one sign for both weightings, a reversal
        # exists iff at least one of the finite oriented affine functions is negative.
        low,high=0.,1.
        if orient:
            for a,b in zip(s*daily,s*per):
                if a<0 and b<0:low,high=1.,0.;break
                if a<0:low=max(low,-a/(b-a))
                if b<0:high=min(high,a/(a-b))
        else:low=high=np.nan
        gate,partial=obj['policy'](.1)
        values=obj['daily'](gate if label=='fallback' else partial)
        D=values.mean();I=values@n/n.sum()
        # Simultaneous band for both extrema of the averaging parameter, per rule.
        raw=obj['daily'](obj['raw'])
        stat=dict(panel=name,rule=label,common_endpoint_sign=orient,nonreversal_low=low,nonreversal_high=high,
                  no_safe_blend=int(low>high) if orient else np.nan,daily10=D,per10=I,
                  covariance_over_mean=I-D,cut10=D/(D-I) if D*I<0 else np.nan)
        shifts=values-raw
        ids=draws(len(n),10)
        for k,v in [('gain',values),('shift',shifts)]:
            wt=n[ids]; d1=v[ids];day=d1.mean(1);obs=(d1*wt).sum(1)/wt.sum(1)
            stat[k+'_gap']=v@n/n.sum()-v.mean()
            stat[k+'_gap_low'],stat[k+'_gap_high']=np.quantile(obs-day,[.025,.975])
        stats.append(stat)
        # Check exact absence or existence of an opposite sign after dropping each date.
        lo=((q.sum(1)[:,None]-q)/(len(n)-1))
        for i,date in enumerate(sorted(obj['d'].u.unique())):
            m=lo[:,i]
            flags.append(dict(panel=name,rule=label,date=date,original=m[-1],full=m[0],minimum=m.min(),maximum=m.max(),
                              same_ends_reversal=int(m[-1]*m[0]>0 and min(np.sign(m[-1])*m)<-1e-8)))
        for floor,dval,ival in zip(c,daily,per):
            out.append(dict(panel=name,rule=label,c=floor,date=dval,issue=ival))
    # Paired resampling of entire dates also resamples their counts of priced issues.
    # The contrast uses the same realized counts on every floor for a given draw.
    ids=draws(len(n),10)
    counts=np.zeros((len(ids),len(n)),np.int32)
    np.add.at(counts,(np.arange(len(ids))[:,None],ids),1)
    Z=counts*n[None,:]
    v=Z/Z.sum(1)[:,None]-counts/len(n)
    v-=n/n.sum()-1/len(n)
    deviation=np.zeros(len(ids))
    for curve in (G,P):
        for j in range(0,len(c),100):
            deviation=np.maximum(deviation,abs(v@curve[j:j+100].T).max(1))
    half=np.quantile(deviation,.95)
    for row in stats:row['gap_uniform_hw']=half
    return out,stats,flags

def blend_ledger(z):
    obj=matrix(z)
    out=[]
    for key,p in zip(['original','full','fallback10','partial10'],[obj['raw'],obj['full'],*obj['policy'](.10)]):
        tab=z[['u','orig']].assign(gain=p).groupby(['u','orig']).gain.agg(['mean','size']).unstack()
        both=tab.dropna()
        share=both['size'][1]/both['size'].sum(axis=1)
        a=both['mean'][1];b=both['mean'][0]
        cov=((share-share.mean())*(a-b)).mean()
        fixed=share.mean()*a.mean()+(1-share.mean())*b.mean()
        pooled=(share*a+(1-share)*b).mean()
        assert abs(fixed+cov-pooled)<1.e-7
        out.append(dict(spec=key,all_dates=len(tab),common_dates=len(both),mean_share=share.mean(),extension=a.mean(),
                        rest=b.mean(),constant=fixed,covariance=cov,common_pooled=pooled,all_pooled=obj['w']@p))
    return out

def analyze(out,items):
    planes=[];stats=[];flags=[]
    for name,df,bank in items:
        z=transactions(name,df.dropna(subset=['y']),bank,1000)
        if name=='AllBills24':save(pd.DataFrame(blend_ledger(z)),out/'Pooling.csv')
        a,b,c=region(matrix(z),name)
        planes+=a;stats+=b;flags+=c
    for data,key in [(planes,'BlendProfiles'),(stats,'BlendStats'),(flags,'LeaveDayPaths')]:
        save(pd.DataFrame(data),out/(key+'.csv'))
