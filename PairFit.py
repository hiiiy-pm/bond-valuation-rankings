"""Common fits for repeated quotes. No test outcomes or PUs are read here."""
from PairInputs import *
import price_model as pm
from HistoryTest import fit_set
from episodes import panel
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesRegressor
ar=pm.ar
def forest(a,b,y,leaf,seed,trees):
    model=ExtraTreesRegressor(n_estimators=trees,max_depth=16,min_samples_leaf=leaf,max_features=.72,random_state=seed,n_jobs=1).fit(a,y)
    off=np.cumsum([0]+[j.tree_.node_count for j in model.estimators_])
    def to_sparse(x):
        ids=(model.apply(x)+off[:-1]).ravel()
        return csr_matrix((np.ones(ids.size),ids,np.arange(0,ids.size+1,trees)),shape=(len(x),off[-1]))
    h=to_sparse(a)
    return to_sparse(b),h.multiply(1./np.maximum(1.,np.asarray(h.sum(axis=0)).ravel())).T.tocsr(),trees

def price(tr,x):
    assert tr.u.max()<x.u.min()
    assert not set(['y','R','S','U','ret','block','fresh','volume','odd'])&set(x)
    cols=list(tr.columns)
    a=(ar(tr.y)*ar(tr.dv))/ar(tr.dv)-pm.standard(tr)
    y=np.arcsinh(a/5.)
    T=np.column_stack([y,np.clip(a/10,-3.,3.),ar(tr.S)*1.5,ar(tr.S)>.5,np.log1p(ar(tr.volume))/6.,abs(y)*.5])
    main=cols[cols.index('quick'):cols.index('amount')+1]
    history=cols[cols.index('history'):cols.index('pastrecords20')+1]
    assert len(main)==101 and len(history)==21
    fs=[]
    for names in [main,main+history]:
        for leaf in [9,18,36]:
            fs.append(forest(ar(tr[names]),ar(x[names]),T,leaf,6415,160))
    r,s,u=ar(tr.R),ar(tr.S),ar(tr.U)
    twin=forest(pm.onefeature(tr),pm.onefeature(x),np.column_stack([r,s,r**.5,s**.5,u**.5]),24,61327,192)
    loc=pm.locations(tr,x)
    result=[]
    for start in range(0,len(x),192):
        end=min(len(x),start+192)
        d=x.iloc[start:end]
        def weights(t,screen):
            f,h,trees=t
            raw=(f[start:end]@h).toarray()/trees
            return pm.weights(tr,d,raw,1.,screen)
        l={k:(q[0],q[1][start:end]) for k,q in loc.items()}
        market=pm.wm(pm.assemble(tr,d,l,'pooled',.5,.5),np.mean([weights(t,False) for t in fs],axis=0))
        W=weights(twin,True)
        pooled=pm.wm(pm.assemble(tr,d,l,'pooled',1.,1.),W)
        sep=pm.wm(pm.assemble(tr,d,l,'last',1.,1.),W)
        prior=market+(sep-pooled)*ar(d.Lcount>0)
        ans=d[META+['kind','source','orig_tm','orig_h']].copy()
        ans['V']=market*ar(d.dv)
        ans['F']=prior*ar(d.dv)
        result.append(ans)
    out=pd.concat(result,ignore_index=True)
    assert np.isfinite(out[['V','F']]).all().all()
    return out

def previous(dest,i,cut):
    # Fit on earlier priced observations, with the historical order unchanged.
    df=load('Training')
    raw=[];snap=[]
    for tag in ['train23','train24','train25']:
        z=df[(df.panel==tag)&(df.u<cut)].reset_index(drop=True)
        if not len(z):continue
        b=book(tag)
        raw.append(fit_set(z,b))
        q=read(dest/(tag+'_Inputs.csv'))
        q=q[(q.u<cut)&q.kind.isin(['E','L'])].reset_index(drop=True)
        q=pd.concat([q,panel(q,b,'labels')],axis=1).dropna(subset=['y'])
        snap.append(q)
    return pd.concat(raw,ignore_index=True),pd.concat(snap,ignore_index=True)

def run(dest,years,specs):
    for yr in years:
        cut='2023-07-01' if yr==2023 else str(yr)+'-01-01'
        names={2023:['train23'],2024:['AllBills24'],2025:['Development','train25'],2026:['Development']}[yr]
        x=pd.concat([read(dest/(nm+'_Inputs.csv')) for nm in names],ignore_index=True)
        x=x[(x.u>=cut)&(x.u.str.startswith(str(yr)))].reset_index(drop=True)
        assert not x.duplicated(ID+['kind']).any()
        raw,snap=previous(dest,yr,cut)
        assert len(raw)=={2023:817,2024:1656,2025:3032,2026:4449}[yr]
        for spec,tr in [('EventFit',raw),('ClockFit',snap)]:
            if spec not in specs:continue
            y=x if spec=='EventFit' else x[x.kind.isin(['E','L'])].reset_index(drop=True)
            print(yr,spec,len(tr),'train through',tr.u.max(),len(y),'valuations',flush=True)
            p=price(tr,y)
            p['fit']=spec;p['trainN']=len(tr)
            file=dest/(str(yr)+'_'+spec+'.csv')
            save(p,file)
            print('Saved',file.name,digest(file)[:12],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--years',type=int,nargs='+',default=[2024,2025,2026,2023])
    p.add_argument('--specs',nargs='+',default=['EventFit','ClockFit'])
    args=p.parse_args()
    run(args.out,args.years,args.specs)
