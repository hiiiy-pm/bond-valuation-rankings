"""Re-estimation starts at the archived predictor matrix and public cash records."""
from rules import *
from episodes import panel,books
from diagnoses import analyze
from stats import score,omissions,bs
from bounds import post
import argparse
HOME=Path(__file__).resolve().parent
DATA=HOME/'Data'
def load(n):return read(DATA/(n+'.csv'))
def book(tag):return books(load(tag+'_Cash'))
def features(d,bank):
    cut={(row.u,row.m):(row.tm+1)*60 for row in d.itertuples()}
    obs={k:tuple(u[v[0]<cut[k]] for u in v) for k,v in bank.items() if k in cut}
    x=pd.concat([d,panel(d,obs,'features')],axis=1)
    return x,levels(x,obs,False)
def train():
    a=load('Training')
    tr=[];risk=[]
    for tag in ['train23','train24','train25']:
        d=a[a.panel==tag].reset_index(drop=True);g=book(tag)
        p=pd.concat([d,panel(d,g,'features'),panel(d,g,'labels')],axis=1)
        tr.append(p[p.y.notna()]);risk.append(levels(p,g,True))
    return pd.concat(tr,ignore_index=True),pd.concat(risk,ignore_index=True)
def verify(s,k):
    ref=load(k+'_Reference')
    assert np.array_equal(ref[KEY],s[KEY])
    for j in ref.columns[3:]:
        np.testing.assert_allclose(s[j],ref[j],rtol=1.e-8,atol=1.e-7,equal_nan=True,err_msg=k+' '+j)
def replay(k,tr,risk,out):
    p=load(k)
    bank=book(k)
    qlist=[]
    for y in sorted(p.u.str[:4].unique()):
        g=p[p.u.str.startswith(y)].reset_index(drop=True)
        x,test=features(g,bank)
        a=tr[tr.u<y].reset_index(drop=True)
        print(k,y,len(a),'training rows',len(g),'decisions',flush=True)
        q=forecasts(a,x,risk[risk.u<y],test,k=='Transfer')
        qlist.append(q)
    q=pd.concat(qlist,ignore_index=True)
    save(q,out/(k+'_Forecasts.csv'))
    z=pd.concat([q,analyze(q,bank)],axis=1)
    if 'old_valid' not in z:z['old_valid']=0
    verify(z,k)
    from WholeLots import whole
    save(whole(z,bank),out/(k+'_WholeLots.csv'))
    from Attribution import explain
    explain(z,bank,tr,out,k)
    b,m=post(z,bank)
    g=m[m.support==1]
    f=pd.DataFrame([dict(test='equal volume',**bs(m,m.excess*100)),dict(test='equal lots',**bs(g,g.lot_excess*100))])
    for label,v in [('Results',z),('Scores',score(z)),('Omit',omissions(z)),('Bounds',b),('Frontier',m),('Controls',f)]:
        save(v,out/(k+'_'+label+'.csv'))
    if k=='Transfer':
        from Identity import controls
        controls(z,load('Transfer_Cash'),out)
    print(k,'verified',z.y.count(),'priced cases',int(z.mixed.sum()),'mixed',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--skip-figures',action='store_true')
    args=a.parse_args();dest=args.out.resolve();assert not dest.is_relative_to(HOME)
    tr,risk=train()
    for k in ['Transfer','Development']:replay(k,tr,risk,dest)
    from Marks import external
    external(DATA,dest)
    from Transmission import run
    run(tr,load,book,features,dest,DATA)
