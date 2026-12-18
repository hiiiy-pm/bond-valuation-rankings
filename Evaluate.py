"""Positive paired gains favor conditional calibration. Intervals condition on the estimated forecasts."""
from stats import bs,difference,ar,day,pd,np,save
def evaluate(z,out,k):
    results=[];omitted=[]
    d=z[z.y.notna()].copy()
    labels={'all':d.y.notna(),'shared':d.simple.notna(),'short':d.K<60,'middle':d.K.between(60,750),'long':d.K>750,
            'returns':d.R>0,'no_returns':d.R==0,'mixed':(d.R>0)&(d.R<1),'small_majority':d.S>.5,
            'unseen_majority':d.U>.5,'return_majority':d.R>.5,'eligible':d.eligible==1,'no_level':d.eligible==0}
    if 'new_issue' in d:labels['new_issue']=d.new_issue==1
    if 'priorDI' in d:labels['DI']=d.priorDI.notna()
    for yr in sorted(d.u.str[:4].unique()):
        inyear=d.u.str.startswith(yr)
        if not inyear.all():
            for field in ['all','shared','short','middle','long']:labels[yr+'_'+field]=inyear&labels[field]
    for j in [1,2]:labels['half'+str(j)]=(d.u.str[5:7].astype(int)<=6)==(j==1)
    for s,flag in labels.items():
        g=d[flag]
        if not len(g):continue
        def add(name,v,main=False):
            a=ar(v)
            for b in ([10,5,20] if main and s in ['all','shared','short','long'] else [10]):
                r=bs(g,a,b)
                if r:results.append(dict(sample=s,metric=name,**r))
            if main and s in ('all','shared') and np.isfinite(a).any():
                w=g[np.isfinite(a)].copy();w['gain']=a[np.isfinite(a)]
                for key,p in [('month',w.u.str[:7]),('issue',w.m),('day',w.u)]:
                    if key=='day':
                        vals=day(w,w.gain)
                        if len(vals)>1:
                            for val,x in ((vals.sum()-vals)/(len(vals)-1)).items():omitted.append((s,name,key,val,x))
                        continue
                    for val in sorted(p.unique()):
                        a1=w[p!=val]
                        if len(a1):omitted.append((s,name,key,val,day(a1,a1.gain).mean()))
        for n in 'market simple prior complex'.split():
            add('loss_'+n,abs(g[n]-g.y)*g.dv)
        for n in ('market simple prior prelim common noR share price marketOnly flatMarket projected limited free marketFull marketNoR noMatch unweighted priorDI incumbent equalSign').split():
            if n in g:add(n,difference(g,n,'complex'),n in ('market','simple','prior','prelim','common','noR','marketOnly'))
        for n in ['fresh','clean','novel','ret','odd','no_excess','block']:add('target_'+n,difference(g,'market','complex',n))
        add('hull',difference(g,'prior','limited'))
        add('duration',difference(g,'limited','prelim'))
        add('hull_weighted',difference(g,'free','prelim'))
        add('separate_R_on_market',difference(g,'marketNoR','marketFull'))
        add('unconditioned_vs_common',difference(g,'marketOnly','flatMarket'))
        add('share_MSE_gain',(g.naiveR-g.R)**2-(g.piR-g.R)**2,True)
        add('share_MSE',(g.piR-g.R)**2)
        add('share_MAE_gain',abs(g.naiveR-g.R)-abs(g.piR-g.R))
        add('return_mean',g.R);add('return_forecast',g.piR)
        add('VWAP_outside',g.outside)
        step=g.complex-g.market
        delta=difference(g,'market','complex')
        add('change',abs(step)>1.e-8)
        add('right',np.where(abs(step)>1.e-8,step*(g.y-g.market)>0,np.nan))
        add('win',delta>1.e-8);add('harm',delta< -1.e-8)
        add('wrong_loss',np.where(step*(g.y-g.market)<=0,np.maximum(-delta,0.),0.))
        add('overshoot_loss',np.where(step*(g.y-g.market)>0,np.maximum(-delta,0.),0.))
    save(pd.DataFrame(results),out/(k+'_Evaluation.csv'))
    save(pd.DataFrame(omitted,columns=['sample','metric','drop','key','mean']),out/(k+'_Omissions.csv'))

