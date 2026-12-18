"""Rolling boundary check. July–November history contributes with no look-ahead."""
from Channel import *
GROUPS=['transport','folded','unit','unmoved','zeroR','maxR','conditional_null','separation','score_shift','mass','history_n']
def joint(d,bank,a,features,log=None):
    x,test=features(d,bank)
    z=static(a,x,test)
    lo,hi=marks(x,test)
    t=pd.to_datetime(z.u).to_numpy().astype('datetime64[D]').astype(int)
    L=np.log(np.maximum(2.,ar(z.dv)*2520./ar(z.c)-1.)+18.)
    p=ar(z[['piU','piS','piR']]);v=ar(z.market);l=ar(z.muR)
    vals=np.zeros((len(z),11));seen=np.zeros(len(z),bool)
    labels=np.full((len(z),5),np.nan)
    def release(date,ii,f):
        for i in ii:
            jj=np.flatnonzero(seen&((z.eligible.iat[i]==1)|(labels[:,4]==0)))
            if not len(jj):continue
            w=kernel(z,p,np.array([i]),jj,t,L,False)[0]
            y,rr,u,s,r=labels[jj].T
            old=y-v[jj]
            rr=np.where(r>0,rr,0.)
            transfer=np.clip(rr-l[jj]+l[i],lo[i],hi[i])
            e=old+r*((transfer-v[i])-(rr-v[jj]))
            q,r0,sep,signal=mix(e,w,labels[jj,2:],p[i])
            alt=location(old,np.atleast_2d(w/w.sum()),w.sum())[0]
            vals[i,:]=[*q[:3],alt,*q[3:],r0,sep,signal,w.sum(),len(jj)]
        for j,k in enumerate(GROUPS):f[k]=vals[ii,j]+(v[ii] if j<6 else 0.)
        if log:log(date,'quotes',f)
        q=panel(f,bank,'labels')
        if log:log(date,'labels',q)
        labels[ii]=ar(q[['y','ret','U','S','R']])
        seen[ii]=np.isfinite(labels[ii,0])
        return q
    g=sequence(z,release)
    for j,k in enumerate(GROUPS):g[k]=vals[:,j]+(v if j<6 else 0.)
    return g
def compare(h,keys,out):
    assert len(keys)==106 and not keys.duplicated(['u','m']).any()
    assert not h.duplicated(['u','m']).any()
    z=h.merge(keys[['u','m']],on=['u','m'],how='inner',validate='one_to_one')
    save(z,out/'Edge_Prices.csv')
    p=z[z.y.notna()].copy()
    mask={'all':p.y.notna(),'short':p.K<60,'middle':p.K.between(60,750),'long':p.K>750,
          'both_new':p.both_new==1,'December':p.u>='2026-12-01','paired':p.simple.notna()}
    score=[]
    for sample,valid in mask.items():
        g=p[valid]
        if not len(g):continue
        def put(model,key,v):
            for length in [10,5,20]:
                r=bs(g,v,length)
                if r:score.append(dict(sample=sample,model=model,metric=key,**r))
        for model in ['unit','complex','marketFull']:
            for key in ['market','simple','folded','unmoved','prior','complex','noR','marketOnly','marketFull']:
                if model!=key:put(model,key,difference(g,key,model))
        put('share','mse',(g.naiveR-g.R)**2-(g.piR-g.R)**2)
        put('unit','movement',(g.folded-g.unit).abs()*g.dv)
        yhat=np.minimum(g[['zeroR','maxR']].max(axis=1),np.maximum(g[['zeroR','maxR']].min(axis=1),g.y))
        put('unit','outside',(g.y-yhat).abs()>1.e-8)
    for model in ['unit','complex','marketFull']:
        for key in ['market','simple','folded']:
            a=p.loc[p[key].notna()].copy()
            a['gain']=difference(a,key,model)
            same=pd.concat([a[a.K<60].groupby('u').gain.mean().rename('lo'),a[a.K>750].groupby('u').gain.mean().rename('hi')],axis=1).dropna().reset_index()
            if len(same):
                for tag,val in [('same_short',same.lo),('same_long',same.hi),('same_delta',same.hi-same.lo)]:
                    q=bs(same.assign(m='paired'),val)
                    q['bills']=np.nan
                    score.append(dict(sample=tag,model=model,metric=key,**q))
    save(pd.DataFrame(score),out/'Edge_Scores.csv')
    return z
def run(load,book,features,out):
    a=load('CouponTraining')
    b=book('CouponTraining')
    tr=pd.concat([features(a,b)[0],panel(a,b,'labels')],axis=1).dropna(subset=['y']).reset_index(drop=True)
    h=joint(load('Edge'),book('Edge'),tr,features)
    z=compare(h,load('Edge_Keys'),out)
    ref=load('Edge_Calibration')
    assert np.array_equal(z[KEY],ref[KEY])
    for col in ref.columns[3:]:
        np.testing.assert_allclose(z[col],ref[col],rtol=1.e-8,atol=1.e-7,equal_nan=True,err_msg='Edge '+col)
    print('Boundary prices verified',z.y.count(),flush=True)
