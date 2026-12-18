"""Monetary importance of a changed ranking, with date-block resampling of the original case statistic."""
from price_model import np,pd,save,read
from stats import draws
def run(out):
    z=read(out/'Ranking_Cases.csv')
    data=[];sums=[];delta=[];omit=[];size=[];audit=[]
    for k,d in z.groupby('panel',sort=False):
        cols=['u','m','h']
        matrix=read(out/(k+'_Prices.csv'))
        dv=matrix[cols+['dv']]
        a=(matrix.market-matrix.prior).abs()*matrix.dv
        for band,sub in [('all',matrix),('short',matrix[matrix.K<60]),('middle',matrix[matrix.K.between(60,750)]),('long',matrix[matrix.K>750])]:
            if len(sub):
                for level in [0.,1.,10.,25.,50.,100.,250.]:
                    audit.append(dict(panel=k,band=band,tolerance=level,n=len(sub),screened=(a.loc[sub.index]<=level).sum(),remaining=(a.loc[sub.index]>level).sum()))
        g=d.merge(dv,on=cols,validate='many_to_one')
        assert len(g)==len(d)
        g['money']=np.minimum(g.cost_after,g.cost_before)
        g['rate']=g.money/g.dv
        g['relative']=g.money/g.quote_gap
        g['band']=np.select([g.K<60,g.K>750],['short','long'],'middle')
        assert (g.money<=g.quote_gap+1.e-6).all()
        assert (g.money.gt(0)==g.switch.eq(1)).all()
        data.append(g[cols+['panel','arm','band','money','rate','dv','relative','quote_gap']])
        for name,r in g.groupby('arm',sort=False):
            for band,w in list(r.groupby('band'))+[('all',r)]:
                e=w[w.switch==1]
                for level in [0.,1.,10.,25.,50.,100.,250.]:
                    room=int((w.quote_gap>level).sum());flips=int((w.money>level).sum())
                    assert room>=flips
                    size.append(dict(panel=k,arm=name,band=band,tolerance=level,n=len(w),room=room,full=flips,conditional=100.*flips/room if room else np.nan,relative_half=int((w.relative>.5).sum())))
                sums.append(dict(panel=k,arm=name,band=band,n=len(w),dates=w.u.nunique(),issues=w.m.nunique(),
                    switches=len(e),pct=100*len(e)/len(w),above1=(w.money>1).sum(),above10=(w.money>10).sum(),
                    above50=(w.money>50).sum(),above100=(w.money>100).sum(),
                    median_amount=e.money.median(),median_scaled=e.rate.median(),median_d=e.dv.median(),
                    median_quote=e.quote_gap.median(),median_all_quotes=w.quote_gap.median(),median_r=e.r.median()))
            if not {'short','long'}<=set(r.band):continue
            u=r[r.band!='middle']
            days,ix=np.unique(u.u,return_inverse=True)
            n=len(days)
            f=draws(n,10) if n>=20 else None
            for label,values in [('switch',u.switch),('over10',u.money>10.),('over50',u.money>50.),
                                ('over100',u.money>100.),('scaled1',u.rate>1.),('relative_half',u.relative>.5)]:
                base={};trials={};parts={}
                for h in ['short','long']:
                    pick=np.asarray(u.band==h)
                    den=np.bincount(ix,weights=pick,minlength=n)
                    num=np.bincount(ix,weights=pick*np.asarray(values,float),minlength=n)
                    base[h]=100.*num.sum()/den.sum()
                    parts[h]=(num,den)
                    if f is not None:
                        trials[h]=100.*num[f].sum(1)/den[f].sum(1)
                valid=min(u.groupby('band').u.nunique())>=20
                low,high=(np.quantile(trials['long']-trials['short'],[.025,.975]) if valid else (np.nan,np.nan))
                common=(parts['long'][1]>0)&(parts['short'][1]>0)
                same=(100*np.mean(parts['long'][0][common]/parts['long'][1][common]-parts['short'][0][common]/parts['short'][1][common]) if common.any() else np.nan)
                delta.append(dict(panel=k,arm=name,metric=label,days=n,both_days=common.sum(),short=base['short'],long=base['long'],
                                  diff=base['long']-base['short'],low=low,high=high,paired_date_diff=same))
                if valid:
                    for j in range(len(days)):
                        both={h:100*(b.sum()-b[j])/(a.sum()-a[j]) for h,(b,a) in parts.items() if a.sum()!=a[j]}
                        if len(both)==2:omit.append(dict(panel=k,arm=name,metric=label,remove='date',key=days[j],diff=both['long']-both['short']))
                    for issue in sorted(u.m.unique()):
                        v=u.assign(response=np.asarray(values,float))
                        v=v[v.m!=issue].groupby('band').response.mean()
                        if len(v)==2:omit.append(dict(panel=k,arm=name,metric=label,remove='issue',key=issue,diff=100.*(v['long']-v['short'])))
    detail=pd.concat(data,ignore_index=True)
    primary=detail[detail.arm=='prior']
    expected=read(out/'Margin_Counts.csv')
    for r in expected.itertuples(index=False):
        assert (primary[primary.panel==r.panel].money>r.tolerance).sum()==r.full
    save(pd.DataFrame(audit),out/'Quote_Screen.csv')
    save(pd.DataFrame(size),out/'Quote_Room.csv')
    save(detail,out/'Tenor_Margins.csv')
    save(pd.DataFrame(sums),out/'Tenor_Summary.csv')
    save(pd.DataFrame(delta),out/'Tenor_Contrasts.csv')
    save(pd.DataFrame(omit),out/'Tenor_Omissions.csv')
    print('Maturity contrasts verified',len(detail),flush=True)
