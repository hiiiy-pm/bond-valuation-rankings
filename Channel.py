"""Post-test mechanism analysis using random-unit conditioning of WHOLE price errors.

The distribution given an R tag is tilted by the realized R share. This is
not the distribution conditional on a day containing at least one R unit.
"""
from Condition import *
from stats import bs,difference
def location(z,mass,n):
    # Unique pseudo-Huber center, scale 4. Six zero-residual units of prior weight.
    a,b=min(0.,z.min()),max(0.,z.max())
    left=np.full(len(mass),a);right=np.full(len(mass),b)
    for _ in range(52):
        mid=.5*(left+right)
        e=(z[None,:]-mid[:,None])
        score=n*np.sum(mass*(e/np.hypot(1.,e/4.)),axis=1)-6.*mid/np.hypot(1.,mid/4.)
        left=np.where(score>0,mid,left)
        right=np.where(score>0,right,mid)
    return .5*(left+right)
def mix(z,w,shares,p):
    n=w.sum();prob=w/n
    prior=prob@shares
    # Shrink every conditional law towards the same unconditional law. 
    # The large-pool law uses the same smoothing to keep that contrast exact.
    def cond(x):
        t=w*x
        return (t+prior_weight*prob)/(t.sum()+prior_weight)
    prior_weight=1.
    U,S,R=shares.T
    u,s,r=p
    unit=np.stack([cond(U),cond(S),cond(R)])
    a=prior[0]+prior[2]
    r0=(1.-s)*(prior[2]/a if a>0 else .5)
    collapsed=np.array([1.-s-r0,s,r0])
    masses=np.stack([prob,collapsed@unit,p@unit,np.array([1.-s,s,0.])@unit,np.array([0.,s,1.-s])@unit])
    np.testing.assert_allclose(masses.sum(1),1.,atol=1.e-10)
    q=location(z,masses,n)
    # Signed score at the collapsed quote, measured before observing today's records.
    g=(z-q[1])/np.hypot(1.,(z-q[1])/4.)
    separation=(unit[2]-unit[0])@g
    move=(r-r0)*separation
    assert move*(q[2]-q[1])>=-1.e-8
    return q,r0,separation,move
def one_year(d,lo,hi):
    z=d.copy().reset_index(drop=True)
    t=pd.to_datetime(z.u).to_numpy().astype('datetime64[D]').astype(int)
    L=np.log(np.maximum(2.,ar(z.dv)*2520./ar(z.c)-1.)+18.)
    p=ar(z[['piU','piS','piR']]);v=ar(z.market);l=ar(z.muR)
    vals=np.zeros((len(z),11))
    seen=np.zeros(len(z),bool)
    labels=np.full((len(z),5),np.nan)
    for date,ii in z.groupby('u',sort=True).indices.items():
        for i in ii:
            jj=np.flatnonzero(seen&((z.eligible.iat[i]==1)|(labels[:,4]==0)))
            if not len(jj):continue
            w=kernel(z,p,np.array([i]),jj,t,L,False)[0]
            y,rr,u,s,r=labels[jj].T
            # Condition nonreturn error on the joint observed share vector in the donor.
            old=y-v[jj]
            rr=np.where(r>0,rr,0.)
            transfer=np.clip(rr-l[jj]+l[i],lo[i],hi[i])
            e=old+r*((transfer-v[i])-(rr-v[jj]))
            q,r0,sep,signal=mix(e,w,labels[jj,2:],p[i])
            alt=location(old,np.atleast_2d(w/w.sum()),w.sum())[0]
            vals[i,:]=[*q[:3],alt,*q[3:],r0,sep,signal,w.sum(),len(jj)]
        labels[ii]=ar(z.iloc[ii][['y','ret','U','S','R']])
        seen[ii]=np.isfinite(labels[ii,0])
    for i,k in enumerate(['transport','folded','unit','unmoved','zeroR','maxR','conditional_null','separation','score_shift','mass','history_n']):
        z[k]=vals[:,i]+(v if i<6 else 0.)
    return z
def channel(d,bank,features,out,k):
    yy=[]
    for year,a in d.groupby(d.u.str[:4]):
        a=a.reset_index(drop=True)
        from episodes import split
        bands=[]
        for row in a.itertuples():
            _,q,_,v=split(row,bank,True)
            pr=v[q>1000]
            bands.append((min(pr),max(pr)) if len(pr) else (0.,0.))
            assert bool(len(pr))==bool(row.eligible)
        lo,hi=np.asarray(bands).T
        a['one_price']=(lo==hi)&(a.eligible==1)
        yy.append(one_year(a,lo,hi))
    z=pd.concat(yy,ignore_index=True)
    save(z[KEY+['transport','folded','unit','unmoved','zeroR','maxR','conditional_null','separation','score_shift','mass','history_n']],out/(k+'_Channel.csv'))
    floor=z[['zeroR','maxR']].min(axis=1)
    ceil=z[['zeroR','maxR']].max(axis=1)
    for field in ['unit','folded']:
        assert ((z[field]>=floor-1.e-7)&(z[field]<=ceil+1.e-7)).all()
    z['attainable']=(ceil-floor)*z.dv
    z['best']=np.minimum(ceil,np.maximum(floor,z.y))
    data=[]
    q=z[z.y.notna()].copy()
    def add(q,s,key,v):
        r=bs(q,v)
        if r:data.append(dict(sample=s,metric=key,**r))
    for s,flag in [('all',q.y.notna()),('shared',q.simple.notna()),('short',q.K<60),('middle',q.K.between(60,750)),('long',q.K>750),
             ('mixed',(q.R>0)&(q.R<1)),('returns',q.R>0),('no_returns',q.R==0),('eligible',q.eligible==1),
             ('single',q.one_price),('small_majority',q.S>.5)]:
        g=q[flag]
        if not len(g):continue
        for key in ['market','simple','complex','common','noR','transport','folded','unmoved','prior','marketOnly','marketFull','incumbent','priorDI']:
            if key in g:add(g,s,key,difference(g,key,'unit'))
        add(g,s,'movement',abs(g.unit-g.folded)*g.dv)
        add(g,s,'width',g.attainable)
        add(g,s,'ceiling',difference(g,'folded','best'))
        add(g,s,'outside_band',(abs(g.y-g.best)>1.e-8))
        add(g,s,'market_ceiling',difference(g,'market','best'))
        add(g,s,'benefit',np.maximum(0.,difference(g,'folded','unit')))
        add(g,s,'cost',np.maximum(0.,-difference(g,'folded','unit')))
        from stats import draws
        den=ar(day(g,abs(g.unit-g.folded)*g.dv))
        num=ar(day(g,difference(g,'folded','unit')))
        if den.mean()>1.e-12 and len(num)>=20:
            samp=draws(len(num),10)
            ratio=lambda b,a:b.mean(axis=1)/a.mean(axis=1)
            v=ratio(num[samp],den[samp])
            t=bs(g,difference(g,'folded','unit'))
            t['mean']=num.mean()/den.mean()
            t['low'],t['high']=np.quantile(v,[.025,.975])
            data.append(dict(sample=s,metric='efficiency',**t))
        add(g,s,'freq',abs(g.unit-g.folded)*g.dv>1.)
        add(g,s,'return_gap',(g.piR-g.conditional_null).abs())
        add(g,s,'separation',g.separation.abs())
        add(g,s,'price_transport',difference(g,'unmoved','transport'))
        add(g,s,'size',difference(g,'transport','folded'))
        add(g,s,'generic',difference(g,'market','unmoved'))
        add(g,s,'simple_prior',difference(g,'market','prior'))
    save(pd.DataFrame(data),out/(k+'_Mechanism.csv'))
    return z
