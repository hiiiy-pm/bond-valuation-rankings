"""Refit conditional pricing and replay the later exploratory mechanism tests."""
from Condition import *
from Evaluate import evaluate
from Channel import channel
from stats import bs,day,difference
from episodes import books
def contrasts(d,out,k):
    rows=[]
    p=d.loc[d.y.notna()].copy()
    p['market_gain']=difference(p,'market','complex')
    p['simple_gain']=difference(p,'simple','complex')
    p['noR_gain']=difference(p,'noR','complex')
    for gain in ['market_gain','simple_gain','noR_gain']:
        a=p[p[gain].notna()]
        low=a[a.K<60].groupby('u')[gain].mean()
        high=a[a.K>750].groupby('u')[gain].mean()
        g=(high-low).dropna().rename('gap').reset_index()
        if len(g):
            g['m']='strata'
            r=bs(g,g.gap)
            r.pop('bills')
            rows.append(dict(metric=gain,**r))
    if rows:save(pd.DataFrame(rows),out/(k+'_LongShort.csv'))
def influence(z,tape,out):
    # Post hoc influence of the largest source price, leaving the path fixed.
    t=tape.loc[tape.ticks.idxmax()]
    sel=(z.u==t.u)&(z.m==t.m)
    assert sel.sum()==1 and t.second>=(z.loc[sel,'tm'].iat[0]+1)*60
    p=z.copy()
    extra=tape.drop(index=t.name)
    p.loc[sel,'y']=panel(z.loc[sel],books(extra),'labels').y.iat[0]
    rows=[]
    for sample,q in [('reported',z),('omit_record',p),('omit_origin',z[~sel]),('omit_date',z[z.u!=t.u])]:
        for b in ['market','simple','complex']:
            rows.append(dict(test=sample,comparator=b,MAE=day(q,(q[b]-q.y).abs()*q.dv).mean(),gain=day(q,difference(q,b,'complex')).mean()))
    save(pd.DataFrame(rows),out/'Coupon_Influence.csv')
def run(train,load,book,features,out,data):
    for k in ['Transfer','Development','Coupon']:
        if k=='Coupon':
            tr=load('CouponTraining')
            b=book('CouponTraining')
            x,_=features(tr,b)
            a=pd.concat([x,panel(tr,b,'labels')],axis=1).dropna(subset=['y']).reset_index(drop=True)
            assert len(a)==1086
            d=load(k);b=book(k)
            z=estimate(d,b,a,features)
            influence(z,load('Coupon_Cash'),out)
        else:
            d=load(k);b=book(k)
            old=read(out/(k+'_Results.csv'))
            lst=[]
            for y,g in d.groupby(d.u.str[:4]):
                a=train[train.u<y].reset_index(drop=True)
                legacy=old[old.u.str.startswith(y)].reset_index(drop=True)
                lst.append(estimate(g.reset_index(drop=True),b,a,features,legacy))
            z=pd.concat(lst,ignore_index=True)
        ref=load(k+'_Calibration')
        assert np.array_equal(z[KEY],ref[KEY])
        for col in ref.columns[3:]:
            np.testing.assert_allclose(z[col],ref[col],rtol=1.e-8,atol=1.e-7,equal_nan=True,err_msg=k+' '+col)
        save(z,out/(k+'_Prices.csv'))
        evaluate(z,out,k)
        contrasts(z,out,k)
        channel(z,b,features,out,k)
        print(k,'conditional pricing verified',z.y.count(),flush=True)
    from External_Summary import run as external
    external(data,out)
