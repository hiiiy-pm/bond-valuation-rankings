"""Composition of the ex post mixed-case errors. Re-average within dates after each omission."""
from price_model import read,save,pd,np,day
from stats import bs
def run(out):
    records=[]; summary=[]
    for k in ['Transfer','Development','Coupon','Edge']:
        a=read(out/(k+'_ConditionalDraws.csv'))
        p=a[a.mixed==1].copy()
        p['delta']=p.adverseN-p.adverseA
        # With R known, the two errors are (1-R)|n-nhat| and R|a-ahat| at the observed mix.
        q=day(p,p.delta)
        t0=q.rename('delta').reset_index()
        t0.columns=['u','delta']
        frac=bs(t0.assign(m='day'),(t0.delta>0)*100)
        summary.append(dict(panel=k,share=frac['mean'],low=frac['low'],high=frac['high'],rows=len(p),days=len(q),mean=q.mean(),median_day=q.median(),positive_dates=(q>0.).sum(),negative_dates=(q<0.).sum()))
        for group,t in [('date',p.u),('issue',p.m),('month',p.u.str[:7])]:
            for u in sorted(t.unique()):
                g=p[t!=u]
                if len(g):records.append(dict(panel=k,drop=group,key=u,rows=len(g),days=g.u.nunique(),mean=day(g,g.delta).mean()))
    save(pd.DataFrame(records),out/'Conditional_Omissions.csv')
    save(pd.DataFrame(summary),out/'Conditional_Influence.csv')
if __name__=='__main__':
    import sys
    from pathlib import Path
    run(Path(sys.argv[1]))
