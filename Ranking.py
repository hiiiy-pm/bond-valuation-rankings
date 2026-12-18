"""Ex post sensitivity of fixed valuation pairs. No estimation or quote selection here."""
from price_model import read,save,ar,day,pd,np
from episodes import books,split,weighted
from diagnoses import threshold,circle,side,TOL
from WholeLots import solve
from stats import bs
from types import SimpleNamespace

def compare(x,bank,arm):
    rows=[]
    for p in x[x.y.notna() & (x.R>0) & (x.R<1)].itertuples(index=False):
        _,Q,K,_=split(p,bank,True)
        t,q,k,z=split(p,bank,False)
        large=q>1000
        r=large&np.isin(k,K[Q>1000])
        size=int(q[r].sum())
        assert size>0 and size<int(q.sum())
        v=p.market
        f=getattr(p,arm)
        assert np.isfinite(f)
        m=(v+f)/2
        y=weighted(z,q)
        clean=weighted(z[~r],q[~r])
        ret=weighted(z[r],q[r])
        np.testing.assert_allclose([y,clean,ret],[p.y,p.clean,p.ret],rtol=1e-10,atol=1e-8)
        rank=threshold(q,z,r,v,f)
        if not rank['valid']:continue
        d=SimpleNamespace(**p._asdict())
        d.complex=f
        d.quote_exposed=rank['exposed']
        d.quote_minimum=rank['minimum']
        minimum=solve(d,bank)
        amount=q[r]
        useful=np.sign(y-m)*(z[r]-m)>0
        whole=int(np.isfinite(minimum))
        half=bool(whole and 2*minimum<=size)
        gain=lambda b:p.dv*(abs(b-v)-abs(b-f))
        before,after=gain(y),gain(clean)
        switch=int(rank['flip'])
        leverage=(size/q.sum())*(ret-clean)
        np.testing.assert_allclose(leverage,y-clean,rtol=1e-8,atol=1.e-7)
        assert switch==int(np.sign(y-m)*leverage>abs(y-m)+TOL)
        # For the circular equal-volume comparison a tie after deletion counts as loss of the initial strict ranking.
        equal=1.-circle(z,q,r,m,y-m)
        assert -1.e-7<=equal<=1+1.e-7
        assert abs(after-before)<=2*abs(f-v)*p.dv+1.e-6
        rows.append(dict(u=p.u,m=p.m,h=p.h,K=p.K,arm=arm,n_return=len(amount),n_large=int(large.sum()),return_qty=size,total=int(q.sum()),r=p.R,
           mixed_large=int(q[large&~r].sum()>0),opportunity=int(min(amount)*2<=size),pressure=int(np.any((amount*2<=size)&useful)),
           loss_gap=before,nonreturn_gap=after,movement=abs(leverage)*p.dv,quote_gap=abs(v-f)*p.dv,
           switch=switch,to_market=int(switch and before>0),to_alternative=int(switch and before<0),equal_loss=equal,
           cost_after=switch*abs(after),cost_before=switch*abs(before),gap_change=abs(before-after),
           divisible=rank['fraction'],divisible10=int(rank['fraction']<=.1),divisible50=int(rank['fraction']<=.5),
           whole_possible=whole,whole50=int(half),whole100=int(whole and minimum==size),whole_min=minimum/size))
    return pd.DataFrame(rows)

def run(out,data):
    audits=[]
    for k in ['Development','Transfer','Coupon','Edge']:
        a=read(out/(k+'_Prices.csv'))
        b=books(read(data/(k+'_Cash.csv')))
        for arm in ['prior','simple','complex']:
            d=compare(a,b,arm)
            d.insert(0,'panel',k)
            if k in ['Transfer','Development'] and arm=='prior':
                prev=read(out/(k+'_WholeLots.csv'))
                assert np.array_equal(prev[['u','m']],d[['u','m']])
                np.testing.assert_allclose(d.whole_min,prev.indivisible,atol=1.e-9,equal_nan=True)
                np.testing.assert_allclose(d.divisible,prev.continuous,atol=1.e-9,equal_nan=True)
                assert np.array_equal(d.switch,prev.all_flip)
            audits.append(d)
    g=pd.concat(audits,ignore_index=True)
    save(g,out/'Ranking_Cases.csv')
    rows=[];counts=[]
    for (panel,arm),d in g.groupby(['panel','arm'],sort=False):
        a=dict(panel=panel,arm=arm)
        c={k:int(d[k].sum())for k in 'opportunity pressure switch to_market to_alternative divisible10 divisible50 whole_possible whole50 whole100 mixed_large'.split()}
        flips=d[d.switch==1]
        counts.append(dict(**a,n=len(d),dates=d.u.nunique(),**c,flip_gap=flips.quote_gap.median(),
                         flip_share=flips.r.median(),flip_cost_after=flips.cost_after.median(),flip_cost_before=flips.cost_before.median(),
                         flip_target_move=flips.movement.median(),min_whole=d.whole_min.min()))
        for tag,q in [('all',d),('any_ticket',d[d.opportunity==1]),('adverse_ticket',d[d.pressure==1]),('choice',d[d.mixed_large==1]),('switch',flips)]:
            if q.empty:continue
            for name,v in [('full',100*q.switch),('equal_loss',100*q.equal_loss),('excess',100*(q.switch-q.equal_loss)),
                ('whole50',100*q.whole50),('full_gain',q.loss_gap),('nonreturn_gain',q.nonreturn_gap),
                ('change_gain',q.nonreturn_gap-q.loss_gap),('cost_after',q.cost_after),('cost_before',q.cost_before),('absolute_change',q.gap_change)]:
                rows.append(dict(**a,subset=tag,metric=name,**bs(q,v)))
    save(pd.DataFrame(counts),out/'Ranking_Counts.csv')
    save(pd.DataFrame(rows),out/'Ranking_Contrasts.csv')
    print('Ranking sensitivity verified on',len(g),'paired comparisons',flush=True)
