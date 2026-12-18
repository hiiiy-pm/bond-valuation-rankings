"""Evaluate the original 2,770-observation baseline numerically on development days."""
from PairInputs import *
import price_model as pm
from scipy.sparse import csr_matrix

def locked(x):
    from DataFiles import check_folder
    folder=P/'parameters'
    check_folder(folder)
    z={p.stem:np.load(p,allow_pickle=False) for p in folder.glob('*.npy') if not p.stem.startswith('inside')}
    assert len(z['dv'])==2770 and x.u.min()>'2024-12-30'
    large=pm.block_design(x,False)@z['large_coef']
    small=pm.block_design(x,True)@z['small_coef']
    prev=.5*z['large_fitted']+.5*z['prior']
    residual=z['yn']/z['dv']-prev-.5*z['micro']*(z['small_fitted']-z['large_fitted'])
    loc=.5*large+.5*pm.standard(x)
    masses=z['weight']*z['dv']
    matrices=[]
    for label in ['plain','plus']:
        columns=list(z['columns'])+([] if label=='plain' else list(z['histcols']))
        X=x[columns].to_numpy(dtype=np.float32)
        for size in [9,18,36]:
            a=label+str(size)+'_'
            offset=z[a+'offsets']
            root=offset[None,:-1]
            left,right,feat,cut=[z[a+k] for k in ['children_left','children_right','feature','threshold']]
            current=np.tile(root,(len(X),1))
            rows=np.arange(len(X))[:,None]
            for _ in range(16):
                j=feat[current]
                if (j<0).all():break
                go=X[rows,np.maximum(0,j)]<=cut[current]
                current=np.where(j<0,current,root+np.where(go,left[current],right[current]))
            assert (feat[current]<0).all()
            def sparse(ix):
                return csr_matrix((np.ones(ix.size),ix.ravel(),np.arange(0,ix.size+1,160)),shape=(len(ix),offset[-1]))
            raw=sparse(z[a+'rows']+root)
            norm=np.maximum(1.,np.asarray(raw.sum(axis=0)).ravel())
            matrices.append((sparse(current),raw.multiply(1./norm).T.tocsr()))
    quotes=[]
    for i in range(0,len(x),320):
        sl=slice(i,i+320)
        def weights(mtx):
            f,b=mtx
            w=(f[sl]@b).toarray()/160.*masses[None,:]
            return w/w.sum(1,keepdims=True)
        prob=np.mean([weights(t) for t in matrices],axis=0)
        y=(residual[None,:]+loc[sl,None]+.5*(small[sl]-large[sl])[:,None]*z['micro'][None,:])*x.dv.to_numpy()[sl,None]
        quotes.append(pm.wm(y,prob))
    return np.concatenate(quotes)

def run(dest,cases):
    z=read(cases)
    z=z[z.issue_type=='LTN']
    dev=read(dest/'Development_Inputs.csv')
    early=[]
    qa=[]
    for yr in [2024,2025,2026,2023]:
        a=read(dest/(str(yr)+'_EventFit.csv'))
        if yr in [2025,2026]:
            sub=a.panel=='Development'
            g=dev[dev.u.str.startswith(str(yr))]
            assert np.array_equal(a.loc[sub,ID+['kind']],g[ID+['kind']])
            alt=locked(g)
            adj=(a.loc[sub,'F']-a.loc[sub,'V']).to_numpy()
            a.loc[sub,'V']=alt
            a.loc[sub,'F']=alt+adj
        a=pd.concat([a,read(dest/(str(yr)+'_ClockFit.csv'))],ignore_index=True)
        early.append(a)
        print('replayed',yr,len(a),flush=True)
    q=pd.concat(early,ignore_index=True)
    main=q[q.kind=='Orig'].merge(z,how='inner',on=ID,validate='1:1')
    assert len(main)==len(z)==7051
    assert (main.tm_x==main.tm_y).all()
    for tag,b in main.groupby('panel_y'):
        err0=abs(b.V_x-b.V_y)
        err1=abs(b.F_x-b.F_y)
        qa.append(dict(panel=tag,n=len(b),passV=(err0<1e-5).sum(),passF=(err1<1e-5).sum(),maxV=err0.max(),maxF=err1.max()))
    audit=pd.DataFrame(qa)
    print(audit.to_string(index=False),flush=True)
    save(audit,dest/'Replay.csv')
    save(q,dest/'Predictions.csv')
    assert (audit.passV==audit.n).all() and (audit.passF==audit.n).all()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.cases)
