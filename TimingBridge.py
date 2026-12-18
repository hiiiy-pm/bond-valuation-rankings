"""Local two-sided interpolation and split by valuation time. Exploratory."""
from TimingSource import *
def bridges(z):
    rows=[]
    for name in BASE+EXTRA:
        bank=bank_for(name)
        for p in z[z.panel==name].itertuples():
            if p.tm>=975:continue
            t,q,k=bank[p.u,p.m]
            later=t//60>p.tm
            def price(s):
                mask=t==s
                return (np.average(k[mask]*1.e-8,weights=q[mask])-p.c)*1000
            for mid in [930,960,975]:
                tt=60*mid
                if p.tm>=mid or not (later&(t<tt)).any() or not (later&(t>tt)).any():continue
                left=t[later&(t<tt)].max()
                right=t[later&(t>tt)].min()
                distance=max(tt-left,right-tt)
                if distance>900:continue
                l=price(left);h=price(right)
                exact=bool((t==tt).any())
                w=price(tt) if exact else l+(h-l)*((tt-left)/(right-left))
                rows.append(dict(u=p.u,m=p.m,code=p.code,mid=mid,distance=distance,exact=int(exact),left=l,right=h,w=w))
    return pd.DataFrame(rows)

def run(cases,source,dest):
    z=merged(cases,source)
    a=paired(z,'all')
    a['group']=np.select([a.tm<900,a.tm<960],['pre','inside'],'after16')
    for tag in ['pre','inside','after16']:
        ok=a.group==tag
        a[tag+'Shift']=a.orig*ok
        a[tag+'N']=ok.astype(int)
        a[tag+'F']=a.fail*ok
    part=[reduce(a,basic+[p+'Shift' for p in ['pre','inside','after16']],
          [p+v for p in ['pre','inside','after16'] for v in ['N','F']],'shares','all',wt) for wt in ['equal','volume']]
    save(pd.concat(part,ignore_index=True),dest/'OriginDaily.csv')
    b=bridges(z).merge(a,on=KEY,how='left',validate='m:1')
    f=~b.passed
    b['fix']=np.where(f,gain(b,b.w),b.J)
    b['L']=np.where(f,gain(b,b.left),b.J)
    b['R']=np.where(f,gain(b,b.right),b.J)
    b['minJ']=np.where(b.exact,b.fix,np.minimum(b.L,b.R))
    b['maxJ']=np.where(b.exact,b.fix,np.maximum(b.L,b.R))
    assert ((b.fix>=b.minJ-1.e-6)&(b.fix<=b.maxJ+1.e-6)).all()
    b['fixed']=b.A-b.fix
    b['time']=b.fixed-b.orig
    b['absY']=abs(b.y-b.H)
    b['absW']=abs(b.w-b.H)
    part=[]
    for mid,g in b.groupby('mid'):
        for minutes in [5,15]:
            c=g[g.distance<=60*minutes]
            for design,q0 in [('wide',c),('pre',c[c.tm<900]),('inside',c[c.tm.between(900,959)])]:
                for wt in ['equal','volume']:
                    part.append(reduce(q0,basic+['fix','fixed','time','L','R','minJ','maxJ','absY','absW'],
                                       ['fail','exact'],design,f't{mid}_{minutes}',wt))
    save(pd.concat(part,ignore_index=True),dest/'BridgeDaily.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    run(a.cases,a.source,a.out)
