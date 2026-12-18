"""Offline paired date-block comparisons of VWAP and institutional fallback."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from price_model import read,save
from DailySource import SUP,BASE,COUNTS,METRICS,inputs

SCOPE=['gj','ga','shift','new','old','g0','session','sessionchange','gh','gn']
def opposite(x,y):
    return (x*y<0)&(np.abs(x)>1e-7)&(np.abs(y)>1e-7)

def simulate(a,k,columns,groups=None):
    # Circular paired resampling. Chunked for memory. One seed per design.
    v=a[columns].values
    rng=np.random.default_rng(1625)
    m=len(a);samples=np.zeros((9999,len(columns)))
    blocks=[np.arange(m)] if groups is None else [np.flatnonzero(groups==u) for u in sorted(set(groups))]
    for pos in blocks:
        n=len(pos)
        starts=rng.integers(n,size=(9999,(n+k-1)//k),dtype=np.int32)
        j=np.arange(k,dtype=np.int32)
        for start in range(0,9999,256):
            idx=((starts[start:start+256,:,None]+j)%n).reshape(len(starts[start:start+256]),-1)[:,:n]
            samples[start:start+256]+=v[pos[idx]].sum(axis=1)/m
    qs=np.quantile(samples,[.025,.975,.0125,.9875,.00625,.99375],axis=0)
    rows=[]
    for j,c in enumerate(columns):
        rows.append(dict(measure=c,point=v[:,j].mean(),lo=qs[0,j],hi=qs[1,j],pairlo=qs[2,j],
                         pairhi=qs[3,j],fourlo=qs[4,j],fourhi=qs[5,j]))
    return rows

def evaluate(cases,extra,out,derived):
    a=inputs(cases,extra)
    b=read(derived/'ByDate.csv')
    main=b[(b.spec=='all')&b.panel.isin(BASE)].sort_values(['panel','u']).set_index(['panel','u'])
    x=a.groupby(['panel','u'])
    assert (main.n==x.size()).all()
    assert (main.lost==x.lost.sum()).all() and (main.fail==x.after.size()-x.after.sum()).all()
    for col in ['gj','g0','gf']:
        np.testing.assert_allclose(main[col].values,x[col].mean().values,atol=1e-7,rtol=0)
    assert main.n.sum()==8329
    np.testing.assert_allclose(b.ga-b.gj,b['shift'],atol=1.e-7,rtol=0)
    np.testing.assert_allclose(b['new']+b.old,b['shift'],atol=1.e-7,rtol=0)
    for k,panels in [('LTN',BASE[:3]),('NTNF',BASE[3:]),('OriginalCoupons',[BASE[i] for i in (3,4,6)])]:
        sel=b[b.panel.isin(panels)&b.spec.eq('all')].sort_values('u')
        grp=b[b.panel.eq(k)&b.spec.eq('all')].sort_values('u')
        assert sel.u.is_unique and sel.u.tolist()==grp.u.tolist()
        np.testing.assert_allclose(sel[METRICS+COUNTS].values,grp[METRICS+COUNTS].values,atol=1.e-7,rtol=0)
    rows=[];boot=[];loo=[];halves=[]
    for (k,tag),g in b.groupby(['panel','spec']):
        g=g.sort_values('u')
        assert g.u.is_unique
        row=dict(panel=k,spec=tag,dates=len(g),n=g.n.sum(),**g[COUNTS].sum().to_dict(),**g[METRICS].mean().to_dict())
        for c in ['gj','ga','shift','gc','gn','session','g0']:row[c+'_equal']=np.average(g[c],weights=g.n)
        row['percent']=100*abs(row['shift'])/row['va']
        row['mean_flip']=bool(opposite(row['gj'],row['ga']))
        row['date_flips']=int(opposite(g.gj,g.ga).sum())
        row['date_positive']=int(((g.gj<0)&(g.ga>0)).sum())
        rows.append(row)
        if tag=='all':
            v=g[['gj','ga','shift']].to_numpy()
            omit=pd.DataFrame((v.sum(axis=0)-v)/(len(g)-1),columns=['gj','ga','shift'])
            omit.insert(0,'date',g.u.values)
            omit.insert(0,'panel',k)
            loo.append(omit)
            for n,group in g.groupby(g.u.str[:4]):
                if len(group)<2:continue
                for s in [1,2]:
                    f=group[group.u.str[5:7].astype(int).le(6)==(s==1)]
                    if f.empty:continue
                    halves.append(dict(panel=k,year=n,half=s,n=f.n.sum(),dates=len(f),**f[['gj','ga','shift','new','old']].mean().to_dict()))
        if tag=='all' or (tag in ['before17','exclude_five','outside_fund','before1815'] and k in ['LTN','NTNF','AllBills24','Coupons24']):
            for length in ([5,10,20] if tag=='all' else [10]):
                for rec in simulate(g,length,SCOPE):
                    boot.append(dict(panel=k,spec=tag,block=length,**rec))
            if tag=='all' and k in ['LTN','NTNF']:
                for rec in simulate(g,10,SCOPE,g.u.str[:4].values):
                    boot.append(dict(panel=k,spec='stratified',block=10,**rec))
    tab=pd.DataFrame(rows)
    save(tab,out/'Comparisons.csv')
    save(pd.DataFrame(boot),out/'Blocks.csv')
    save(pd.concat(loo,ignore_index=True),out/'LeaveDate.csv')
    save(pd.DataFrame(halves),out/'HalfYears.csv')
    key=tab[tab.spec=='all'].set_index('panel')
    rows=[]
    for kind,f in [('date',read(out/'LeaveDate.csv')),('maturity',read(derived/'OmitMaturity.csv'))]:
        for k,g in f.groupby('panel'):
            res=key.loc[k]
            rows.append(dict(panel=k,by=kind,total=len(g),flips=opposite(g.gj,g.ga).sum(),
                        same_pair=((g.gj*res.gj>0)&(g.ga*res.ga>0)).sum(),j_min=g.gj.min(),j_max=g.gj.max(),
                        a_min=g.ga.min(),a_max=g.ga.max(),d_min=g['shift'].min(),d_max=g['shift'].max()))
    save(pd.DataFrame(rows),out/'OmitSummary.csv')
    w=read(derived/'WindowDate.csv')
    rows=[]
    for (k,win),g in w.groupby(['panel','window']):
        g=g.sort_values('u')
        ci=simulate(g,10,['gj','ga','change','new'])
        rows.append(dict(panel=k,window=win,n=g.n.sum(),dates=len(g),**g[['paired_j','paired_a','gj','ga','change','new']].mean().to_dict(),
                      **{c['measure']+'_'+s:c[s] for c in ci for s in ['lo','hi']}))
    save(pd.DataFrame(rows),out/'Timing.csv')
    weights=read(derived/'WeightsDay.csv')
    rows=[]
    for (k,tag),g in weights.groupby(['panel','spec']):
        g=g.sort_values('u')
        counts=['n','whole_fail','priced_fail','pre_fail','all_fail']
        means=['gj','ga','g0','gc','gn','session','priced','gj_volume','ga_volume','g0_volume','gc_volume','gn_volume','session_volume','change','volume_change']
        row=dict(panel=k,spec=tag,dates=len(g),**g[counts].sum().to_dict(),**g[means].mean().to_dict())
        if tag=='all' or (k in ['LTN','NTNF'] and tag=='outside_collation'):
            for h in simulate(g,10,['gj_volume','ga_volume','change','volume_change']):
                row[h['measure']+'_lo']=h['lo']
                row[h['measure']+'_hi']=h['hi']
        rows.append(row)
    save(pd.DataFrame(rows),out/'Weights.csv')
    grid=read(derived/'PricePath.csv')
    save(grid,out/'PricePath.csv')
    for (k,s),group in grid.groupby(['panel','scope']):
        assert len(group)==201
        assert abs(group.gain.iloc[0]-key.loc[k,'gj'])<1.e-6
        assert abs(group.gain.iloc[-1]-key.loc[k,('ga' if s=='all' else 'gc')])<1.e-6
    np.testing.assert_allclose(b.gn,b.g0+b.old,atol=1.e-7,rtol=0)
    paths=read(derived/'Paths.csv')
    for entry in paths.itertuples():
        assert abs(entry.start-key.loc[entry.panel,'gj'])<1.e-6
        assert abs(entry.end-key.loc[entry.panel,('ga' if entry.scope=='all' else 'gc')])<1.e-6
        assert entry.crossings%2==int(opposite(entry.start,entry.end))
    for name in ['Paths','Overlap','Channels','Precision','Cutoffs']:
        save(read(derived/(name+'.csv')),out/(name+'.csv'))
    print(key[['dates','n','gj','ga','shift','new','old','session']].round(4).to_string(),flush=True)
    print('Checked institutional scores, clock experiments and pooled daily paths.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['cases','extra','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--summaries',type=Path,default=SUP/'Summaries')
    args=p.parse_args()
    evaluate(args.cases,args.extra,args.out,args.summaries)
