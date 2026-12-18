"""Prospective-looking rules on a known history. No claim that an agency computes these VWAPs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from price_model import save,read
from stats import draws
from InstitutionInputs import prepare
ROOT=Path(__file__).resolve().parent
N=3
Q=30000

def gain(p,z):
    return abs(p-z.V)-abs(p-z.F)
def avg(v):
    return np.asarray(v).mean()
def weighted(z):
    return (1./z.u.nunique())/z.groupby('u').u.transform('size')
def same(z):
    return z.groupby('u',sort=True).mean(numeric_only=True)

def label(z):
    d=z.copy().reset_index(drop=True)
    d['before']=(d.npost>=N)&(d.Q>=Q)
    d['count_ok']=d.kept_n>=N
    d['qty_ok']=d.remaining>=Q
    d['after']=d.count_ok&d.qty_ok
    d['lost']=d.before&~d.after
    assert not (d.after&~d.before).any()
    d['mixed']=(d.remaining>0)&(d.remaining<d.Q)
    d['fallback']=np.where(d.after,d.B,d.raw)
    d['g0']=gain(d.raw,d)
    d['gf']=gain(d.B,d)
    d['gj']=gain(d.fallback,d)
    d['count']=np.where(d.count_ok,d.gf,d.g0)
    d['quantity']=np.where(d.qty_ok,d.gf,d.g0)
    d['g10']=np.where(d.hshare>=.1,d.gf,d.g0)
    d['group']=np.where(d.qty_ok&(d.group_keep>=N),d.gf,d.g0)
    d['delta']=d.gj-d.g0
    d['cost']=d.gj-d.gf
    d['dif10']=d.gj-d.g10
    d['switch']=(d.g0*d.gj<0)&(abs(d.g0)>1.e-6)&(abs(d.gj)>1.e-6)
    d['chg']=abs(d.fallback-d.raw)
    d['chg_bp']=d.chg/d.dv
    d['chg_vs_full']=abs(d.fallback-d.B)
    d['baseerr']=abs(d.raw-d.V)
    d['both_margins']=d['switch']&(abs(d.g0)>=d.dv)&(abs(d.gj)>=d.dv)
    return d

def bands(z,keys,panel,output):
    by=same(z[keys+['u']])
    for k in [5,10,20]:
        idx=draws(len(by),k)
        for key in keys:
            v=by[key].to_numpy()
            lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975])
            output.append(dict(panel=panel,stat=key,block=k,mean=v.mean(),low=lo,high=hi))

def uncertainty(z,mask,name,group,out):
    # Unflagged price deviations, in scaled units. Prices restricted to nonnegative.
    w=weighted(z).to_numpy()
    g=z.gj.to_numpy(); fix=w[~mask]@g[~mask]
    a=z[mask]
    v=a.V.to_numpy(); f=a.F.to_numpy();raw=a.raw.to_numpy();dv=a.dv.to_numpy()
    s=np.sign(w@g)
    def interval(b):
        step=b*dv
        l=np.maximum(raw-step,-1000*a.c.to_numpy())
        h=raw+step
        gl=abs(l-v)-abs(l-f)
        gh=abs(h-v)-abs(h-f)
        return fix+w[mask]@np.minimum(gl,gh),fix+w[mask]@np.maximum(gl,gh)
    low=fix-w[mask]@abs(f-v); high=fix+w[mask]@abs(f-v)
    possible=s*low< -1e-8 if s>0 else s*high < -1e-8
    crit=np.nan
    assert (v+1000*a.c.to_numpy()>=0).all() and (f+1000*a.c.to_numpy()>=0).all()
    assert np.allclose(interval(0),w@g,atol=1.e-7)
    if possible:
        lower=0.;upper=max(np.maximum(abs(v-raw),abs(f-raw))/dv)+1.
        assert np.allclose(interval(upper),(low,high),atol=1.e-6)
        for _ in range(65):
            mid=(lower+upper)/2
            if min(s*np.array(interval(mid)))< -1.e-10: upper=mid
            else:lower=mid
        crit=upper
    row=dict(panel=name,set=group,observations=len(z),affected=len(a),weight=w[mask].sum(),restored=w@g,
             unrestricted_lo=low,unrestricted_hi=high,critical_bp=crit)
    for dist,key in [(.1,'tenth'),(.5,'half'),(1,'one'),(2,'two'),(5,'five')]:
        row[key+'_lo'],row[key+'_hi']=interval(dist)
    out.append(row)

def analyze(z,name,log):
    z=label(z)
    w=weighted(z)
    effective=z.after&z.mixed
    lost=z.lost
    keys=['g0','gf','gj','g10','count','quantity','delta','cost','dif10','group','baseerr','chg','chg_vs_full']
    row=dict(panel=name,n=len(z),dates=z.u.nunique(),mixed=int(z.mixed.sum()),initial=int(z.before.sum()),passed=int(z.after.sum()),lost=int(lost.sum()),passed_mix=int(effective.sum()),moved=int((z.chg>1.e-6).sum()),switches=int(z['switch'].sum()),strong=int(z.both_margins.sum()),n_switch_full=int(((z.gf*z.g0<0)&(abs(z.gf)>1e-6)&(abs(z.g0)>1e-6)).sum()))
    row.update({k:w@z[k] for k in keys})
    row.update(changed_med=z.loc[effective,'chg'].median(),changed_bp_med=z.loc[effective,'chg_bp'].median(),
               med_lost_q=z.loc[lost,'remaining'].median(),lost_mix=int((lost&z.mixed).sum()))
    for label0,t in [('both',~z.qty_ok&~z.count_ok),('quantity',~z.qty_ok&z.count_ok),('count',z.qty_ok&~z.count_ok)]:
        row[label0+'_fail']=int((t&lost).sum())
        row[label0+'_part']=w@(z.cost*t*lost)
    row['already_part']=w@(z.cost*~z.before)
    assert abs(sum(row[k+'_part'] for k in ['both','quantity','count','already'])-row['cost'])<1.e-6
    for k,ok in [('all_session',(z.session_n>=N)&(z.session_q>=Q)),('published',(z.priced_n>=N)&(z.priced_q>=Q)),('within',z.before),('survivors',z.after),('newly_short',z.lost),('affected',effective)]:
        if (k=='all_session' and z.session_n.isna().all()) or not ok.any():continue
        a=z[ok].copy()
        log['Selection'].append(dict(panel=name,sample=k,n=len(a),dates=a.u.nunique(),initial_weight=w[ok].sum(),**{j:weighted(a)@a[j] for j in ['g0','gf','gj','g10','delta','cost','baseerr']}))
        if k in ['all_session','published']:row[k]=int(ok.sum())
    log['Joint'].append(row)
    bands(z,['g0','gf','gj','delta','cost','dif10'],name,log['Paired'])
    for tag,mask in [('crossing',z.lost),('any_failure',~z.after)]:
        uncertainty(z,mask.to_numpy(),name,tag,log['Bounds'])
    # At fixed ticket count any quantity cutoff has changes only just beyond residual quantities.
    for n in [0,3]:
        effect=(z.gf-z.g0)*(z.kept_n>=n)*w
        q=effect.groupby(z.remaining).sum()
        values=q.sum()-q.cumsum()+row['g0']
        gstart=row['g0']+q.sum()
        assert abs(row['g0']+effect[z.remaining>=Q].sum()-(row['gj'] if n else row['quantity']))<1.e-6
        log['Absolute'].append(dict(panel=name,tickets=n,zero=gstart,minimum=min(values.min(),gstart),maximum=max(values.max(),gstart),original=row['g0'],at30000=(row['gj'] if n else row['quantity'])))
        for threshold,val in zip([0]+list(q.index+1),[gstart]+list(values)):
            log['Steps'].append(dict(panel=name,tickets=n,minimum_units=int(threshold),gain=val))
    day0=same(z[['u','g0','gj','delta']])
    for key in ['u','m']:
        for value,zz in z.groupby(key):
            if key=='u':
                o=(day0.sum()-day0.loc[value])/(len(day0)-1)
            else:
                a=z[z.m!=value]
                o=same(a[['u','g0','gj','delta']]).mean()
            log['Omissions'].append(dict(panel=name,by=key,key=value,**o.to_dict()))
    return z

def sensitivity(z,name,log):
    # Compare pre- and post-screen coverage, preserving a common set of dates as a check.
    before=z[z.before];after=z[z.after]
    common=sorted(set(after.u))
    early=before[before.u.isin(common)]
    t=same(early[['u','g0','gj']]).rename(columns={'g0':'old_raw','gj':'old_joint'})
    t=t.join(same(after[['u','g0','gf']]).rename(columns={'g0':'new_raw','gf':'new_filtered'}))
    t['composition']=t.new_raw-t.old_raw
    t['price']=t.new_filtered-t.new_raw
    t['net']=t.new_filtered-t.old_raw
    assert np.allclose(t.net,t.composition+t.price)
    log['Decomposition'].append(dict(panel=name,common=len(t),initial=len(early),survivors=len(after),**t.mean().to_dict()))
    bands(t.reset_index(),['composition','price','net','old_raw','new_filtered'],name,log['CommonCI'])
    # Common-direction shocks vs independent choices at the bounds.
    w=weighted(z)
    for tag,flag in [('crossing',z.lost),('any_failure',~z.after)]:
        u=w[flag].to_numpy();a=z[flag]
        fixed=w[~flag]@z.loc[~flag,'gj']
        for b in [.1,.25,.5,1,1.5,2,3,4,5,10,20,30]:
            lo=gain(a.raw-b*a.dv,a);hi=gain(a.raw+b*a.dv,a)
            assert (a.raw+1000*a.c-b*a.dv>0).all()
            log['BoundsGrid'].append(dict(panel=name,set=tag,b=b,low=fixed+u@np.minimum(lo,hi),high=fixed+u@np.maximum(lo,hi),
                                          common_minus=fixed+u@lo,common_plus=fixed+u@hi))
    for k,c in [('all',z),('through_noon',z[z.tm<=720]),('after_noon',z[z.tm>720])]:
        if len(c)==0:continue
        lookup=dict(panel=name,subset=k,n=len(c),dates=c.u.nunique(),before=int(c.before.sum()),after=int(c.after.sum()),lost=int(c.lost.sum()))
        for method,wt in [('dates',weighted(c)),('issues',np.ones(len(c))/len(c)),('volume',c.Q/c.Q.sum())]:
            log['TimeWeights'].append(dict(**lookup,weight=method,**{l:wt@c[l] for l in ['g0','gj','gf','g10']}))
    if name=='Coupons23H2':
        for time,subset in [('to_October',z[z.u<'2023-11']),('Nov_on',z[z.u>='2023-11'])]:
            log['TimeWeights'].append(dict(panel=name,subset=time,n=len(subset),dates=subset.u.nunique(),before=int(subset.before.sum()),after=int(subset.after.sum()),lost=int(subset.lost.sum()),weight='dates',**{l:weighted(subset)@subset[l] for l in ['g0','gj','gf','g10']}))
    # The uncertainty radius restricts price deviations; it is not an exact yield shock.

def external_summary(out):
    a=read(out/'CVM_dates.csv')
    q=read(ROOT/'Institution'/'ANBIMA_day.csv')
    q=q.rename(columns={'mark_gain':'external_gain'})
    q['sample']='ANBIMA_'+q['sample']
    results=[]
    for name,b in pd.concat([a,q],ignore_index=True).groupby('sample'):
        row=dict(sample=name,dates=len(b),n=b.n.sum(),after=b.after.sum(),lost=b.lost.sum())
        for k in ['g0','gf','gj','external_gain','cross_only','applied']:
            row[k]=b[k].mean()
            loo=(b[k].sum()-b[k])/(len(b)-1)
            row[k+'_min']=loo.min();row[k+'_max']=loo.max()
        row['preexisting']=row['applied']-row['cross_only']
        row['newly']=row['cross_only']-row['gj']
        drop=(b[['applied','gj']].sum()-b[['applied','gj']])/(len(b)-1)
        row['loo_switch']=int((drop.applied*drop.gj<0).sum())
        results.append(row)
    save(pd.DataFrame(results),out/'Alternatives.csv')

def windows(z,name,log):
    if not name.startswith("Coupons"):return
    elig=z[(z.years>1)&(z.years<=14)&(z.tm<960)].copy()
    support=elig[elig.wide_kept_n>=3].copy()
    out=dict(panel=name,eligible=len(elig),with_raw=int((elig.wide_all_n>=3).sum()),with_filter=len(support),dates=support.u.nunique())
    for tag in ['all','kept']:
        use=support['narrow_'+tag+'_n']>=3
        out['narrow_'+tag]=int(use.sum())
        price=support['narrow_'+tag].where(use,support['wide_'+tag])
        assert price.notna().all()
        support['wideG_'+tag]=gain(support['wide_'+tag],support)
        support['window_'+tag]=gain(price,support)
    support['diff']=support.window_kept-support.window_all
    support['increment']=support['diff']-support.wideG_kept+support.wideG_all
    keep=['wideG_all','wideG_kept','window_all','window_kept','diff','increment']
    out.update({k:weighted(support)@support[k] for k in keep})
    out['window_switch']=int(((support.window_kept*support.window_all<0)&(abs(support.window_kept)>1.e-6)&(abs(support.window_all)>1.e-6)).sum())
    out['new_expansions']=out['narrow_all']-out['narrow_kept']
    log['Clock'].append(out)
    bands(support,keep,name,log['WindowCI'])

def external(z,key):
    b=z[z.median_price.notna()].copy()
    b['external']=(b.median_price-b.c)*1000.
    b['external_gain']=gain(b.external,b)
    b['applied']=np.where(b.after,b.gf,b.external_gain)
    b['cross_only']=np.where(b.lost,b.external_gain,b.gj)
    b['gap_bp']=abs(b.external-b.raw)/b.dv
    b['err0']=abs(b.raw-b.external)
    b['errF']=abs(b.B-b.external)
    b['errJ']=abs(b.fallback-b.external)
    b['err10']=abs(np.where(b.hshare>=.10,b.B,b.raw)-b.external)
    b['improve']=b.err0-b.errJ
    b['protect']=b.errF-b.errJ
    b['position_change']=b.chg*b.median_units/1000
    b['position_gap']=b.chg_vs_full*b.median_units/1000
    b['width']=(b.q75-b.q25)*1000
    b['raw_win']=np.sign(b.g0)
    b['ext_win']=np.sign(b.external_gain)
    b['gate_win']=np.sign(b.gj)
    b['flipped']=(b.raw_win*b.gate_win<0)&(abs(b.g0)>1.e-6)&(abs(b.gj)>1.e-6)
    b['same_ext']=b.flipped&(b.gate_win*b.ext_win>0)&(abs(b.external_gain)>1.e-6)
    b['changed']=(b.chg>1.e-6).astype(int)
    b['vs_full']=(b.chg_vs_full>1.e-6).astype(int)
    b['better']=(b.improve>1.e-6).astype(int)
    b['worse']=(b.improve< -1.e-6).astype(int)
    keys=['g0','gf','gj','g10','external_gain','err0','errF','errJ','err10','improve','protect','applied','cross_only']
    by=same(b[keys+['u']]).reset_index()
    by['sample']=key
    by['n']=b.groupby('u').size().to_numpy()
    by['after']=b.groupby('u').after.sum().to_numpy()
    by['lost']=b.groupby('u').lost.sum().to_numpy()
    out=dict(bad_bp=b.loc[~b.after,'gap_bp'].median(),cross_bp=b.loc[b.lost,'gap_bp'].median(),sample=key,n=len(b),dates=b.u.nunique(),before=int(b.before.sum()),after=int(b.after.sum()),lost=int(b.lost.sum()),
             changed=int(b.changed.sum()),vs_full=int(b.vs_full.sum()),better=int(b.better.sum()),worse=int(b.worse.sum()),
             switch=int(b.flipped.sum()),agreed=int(b.same_ext.sum()),n_reports=b.n_reports.median(),width=b.width.median(),
             med_moved=b.loc[b.changed==1,'chg'].median(),med_holdings=b.loc[b.changed==1,'median_units'].median(),
             median_revaluation=b.loc[b.changed==1,'position_change'].median(),median_vs_filter=b.loc[b.vs_full==1,'position_gap'].median(),
             med_improvement=b.loc[b.changed==1,'improve'].median(),**by[keys].mean().to_dict())
    if len(by)>1:
        for k in ['external_gain','improve','protect']:
            loo=(by[k].sum()-by[k])/(len(by)-1)
            out[k+'_mindrop']=loo.min();out[k+'_maxdrop']=loo.max()
    return out,by

def extra(z,out):
    data=[]
    for kind,b in [('Bills',z[z.issue_type=='LTN']),('Coupons',z[z.issue_type=='NTNF'])]:
        b=b[b.median_price.notna()].copy()
        for key,a,wt in [('main',b,'dates'),('earlier',b[b.tm<1020],'dates'),('issue_days',b,'issues'),
                         ('disclosure_25',b[b.n_reports>=25],'dates'),('session24',b[b.u.str.startswith('2024')],'dates'),
                         ('2024_early',b[(b.u.str.startswith('2024'))&(b.tm<1020)],'dates'),
                         *[('omit_'+m,b[b.m!=m],'dates') for m in sorted(b.m.unique())]]:
            a=a.copy()
            if a.empty:continue
            v=(a.median_price-a.c)*1000
            ext=gain(v,a)
            w=weighted(a) if wt=='dates' else np.ones(len(a))/len(a)
            mask=a.after.copy()
            if key=='session24':
                mask=(a.session_n>=3)&(a.session_q>=30000)
            # session24 compares all-day eligibility with no removal in the value being scored.
            admissible=a.g0 if key=='session24' else a.gf
            jf=a.g0 if key=='session24' else a.gj
            hybrid=np.where(mask,admissible,ext)
            before=np.where(a.before,a.g0,ext)
            thin=~mask
            item=dict(sample=kind,spec=key,n=len(a),dates=a.u.nunique(),short=int(thin.sum()),weight_short=w@thin.astype(float),
                      initial=w@jf,external=w@ext,replaced=w@hybrid,delta=w@(hybrid-jf),no_filter=w@before,
                      gap_per1000=w@(abs(v-a.raw)*thin),
                      hybrid_base_error=w@abs(np.where(mask,a.raw if key=='session24' else a.B,v)-a.V),
                      med_holding_gap=(abs(v-a.raw)*a.median_units/1000)[thin].median())
            for q in ['q25','q75']:
                item[q]=w@np.where(mask,admissible,gain((a[q]-a.c)*1000,a))
            for eps in [0,1]:
                cap=eps*a.dv
                item['switch_'+str(eps)]=int(((jf*hybrid<0)&(abs(jf)>np.maximum(cap,1.e-6))&(abs(hybrid)>np.maximum(cap,1.e-6))).sum())
            data.append(item)
    save(pd.DataFrame(data),out/'MarkChecks.csv')
    # Independent calculation of the transfer across originally thin and newly thin cells.
    t=read(out/'Alternatives.csv')
    v=pd.DataFrame(data)
    for key in ['Bills','Coupons']:
        m=t[t['sample']==key].iloc[0]
        a=v[(v['sample']==key)&(v.spec=='main')].iloc[0]
        assert np.isclose(m.applied,a.replaced) and np.isclose(m.gj,a.initial)
    results=[]
    for name,a in z.groupby("panel"):
        wt=weighted(a)
        for tag,fail in [('any_failure',~a.after),('crossing',a.lost)]:
            g=a.gj.to_numpy();dirs=np.sign(a.F-a.V).to_numpy()
            for b in np.linspace(0.,2.,81):
                dir0=b*a.dv*dirs
                adverse=gain(a.raw-dir0,a).where(fail,a.gj)
                helpful=gain(a.raw+dir0,a).where(fail,a.gj)
                results.append(dict(panel=name,set=tag,b=b,low=wt@adverse,high=wt@helpful))
    save(pd.DataFrame(results),out/'Radii.csv')

def small_sample(out):
    by=read(out/'CVM_dates.csv')
    collect=[]
    for panel in ['Bills','Coupons','Combined']:
        a=by[by['sample']==panel].copy()
        for k in [1,3,6]:
            ii=draws(len(a),k)
            targets=dict(original_fallback=a.gj,external_fallback=a.applied,change=a.applied-a.gj,changed_only=a.cross_only-a.gj)
            for key,x in targets.items():
                v=x.to_numpy();boots=v[ii].mean(1)
                lo,hi=np.quantile(boots,[.025,.975])
                collect.append(dict(sample=panel,months=len(a),block=k,stat=key,point=v.mean(),low=lo,high=hi))
    save(pd.DataFrame(collect),out/'MonthBlocks.csv')
    # Mechanical replication of ANBIMA-related aggregates from stored day scores.
    q=read(ROOT/'Institution'/'ANBIMA_day.csv')
    assert q.u.nunique()==5 and len(q)==10
    assert q[q['sample']=='before17'].n.sum()==34
    # Verify algebra and boundary values using two distinct numerical routes.
    g=read(out/'BoundsGrid.csv')
    k=read(out/'Radii.csv')
    c=g.merge(k,on=['panel','set','b'],suffixes=('_a','_b'))
    assert len(c)>=50
    for key in ['low','high']:
        np.testing.assert_allclose(c[key+'_a'],c[key+'_b'],atol=1e-7,rtol=1e-10)

def run(z,out):
    log={k:[] for k in ['Joint','Selection','Bounds','Paired','Omissions','Absolute','Steps','Clock','WindowCI','CVM','TimeWeights','Decomposition','CommonCI','BoundsGrid']}
    samples=[];tables=[]
    for name in ['AllBills24','Coupons24','Extension24','Coupons23H2','Development25','Development26','Coupons26']:
        part=z[z.orig==1] if name=='Extension24' else z[z.panel==name]
        d=analyze(part,name,log)
        sensitivity(d,name,log)
        windows(d,name,log)
        if name!='Extension24':samples.append(d)
    allz=pd.concat(samples,ignore_index=True)
    for name,subset in [('Combined',allz),('Bills',allz[allz.issue_type=='LTN']),('Coupons',allz[allz.issue_type=='NTNF']),('2024',allz[allz.u.str.startswith('2024')]),*list(allz.groupby('panel'))]:
        row,by=external(subset,name)
        log['CVM'].append(row)
        tables.append(by)
    save(pd.concat(tables,ignore_index=True),out/'CVM_dates.csv')
    save(allz,out/'Cases.csv')
    for k,v in log.items():save(pd.DataFrame(v),out/(k+'.csv'))
    external_summary(out)
    extra(allz,out)
    small_sample(out)
    print('Verified institutional comparisons:',len(allz),'non-overlapping valuations,',int(allz.median_price.notna().sum()),'CVM matches.',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--history',type=Path)
    a=ap.parse_args()
    assert __debug__ and not a.out.resolve().is_relative_to(ROOT)
    z=prepare(a.history,a.out) if a.history else read(a.out/'Inputs.csv')
    run(z,a.out)
