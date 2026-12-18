"""Freeze a conditional decomposition at the same forecast origin as the market quote."""
from levels import *
def forecasts(tr,x,dev,test,refit=False):
    assert tr.y.notna().all() and tr.u.max()<x.u.min()
    assert not {'y','R','U','S','ret','odd','clean','volume','block'}&set(x)
    assert not 'truth' in test
    d=x[['u','h','m','tm','prior_date','K','c','dv','panel']].copy()
    for k in ['prior_seen','both_new','source','band']:
        if k in x:d[k]=x[k]
    market=baseline(tr,x) if refit else ar(x.market)
    avail=ar(x.Lcount)>0
    q,beta=local_blend(tr,x)
    d['large']=avail.astype(int);d['market']=market;d['simple']=q;d['slope']=beta
    d['terminal']=ar(x.Lterminal)
    d['incumbent']=np.nan;d['priorDI']=np.nan
    if not refit:
        d['incumbent']=market+ar(x.candidate)
        d['priorDI']=np.where(ar0(x.active)==True,market+ar(x.q_mix),np.nan)
    loc=locations(tr,x)
    w=weights(tr,x,proximity(tr,x,'clock','shares'))
    d['expectR']=w@ar(tr.R)
    def med(name,w=w):return wm(assemble(tr,x,loc,name,1.,1.),w)
    def change(a,b):return np.where(avail,a-b,0.)
    pool=med('pooled');last=med('last');null=med('nolink')
    shift=change(last,pool)
    d['complex']=market+shift
    d['isolated']=market+change(last,null)
    d['unlinked']=market+change(null,pool)
    d['incPlus']=ar(d.incumbent)+shift
    d['pure']=last
    d['half']=market+.5*shift
    alt=weights(tr,x,proximity(tr,x,'plain','shares'))
    d['noClock']=market+change(med('last',alt),med('pooled',alt))
    for mode in ['point','raw','run','volume']:
        d[mode+'Anchor']=market+change(med(mode),pool)
    target,prob=loclevel(tr,x,dev,test)
    d['estimated']=market+change(wm(level_scenarios(tr,x,loc,target),w),pool)
    d['level']=target[1]
    d['signSimple']=np.where(avail,market+abs(shift)*np.sign(q-market),np.nan)
    d['signDI']=np.where(np.isfinite(d.priorDI),market+abs(shift)*np.sign(ar(d.priorDI)-market),np.nan)
    d['signTerminal']=np.where(avail,market+abs(shift)*np.sign(d.terminal-market),np.nan)
    return d

