"""Independently verify the paired LTN score using clipped midpoints and original draws."""
from PairInputs import *
from DataFiles import Folder
from DailyStats import simulate
from DailySource import reference,BASE
from PairSource import main as direct

def audit(dest,price,temp):
    direct(temp,dest/'CashPairs.csv',price)
    with Folder(P/'Derived') as f:
        for k in f.namelist():
            a=read(temp/k)
            b=read(io.BytesIO(f.read(k)))
            pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-8,atol=1e-5)
            print(k,len(a),'identical bytes',f.read(k)==(temp/k).read_bytes())
    x=read(dest/'CashPairs.csv')
    m,_=reference(price)
    x=x[x.panel.isin(BASE[:3])&x.lateJ.notna()].merge(m,on=ID+['code'],validate='1:1')
    assert len(x)==3067
    b=read(dest/'PairIntervals.csv')
    h=(x.pu-x.c)*1000
    for snap,code in [('E','E'),('L','L')]:
        def score(price):
            v=x[snap+'V'];f=x[snap+'F']
            return (2*price-v-f).clip(-abs(v-f),abs(v-f))*np.sign(f-v)
        x[code+'J']=score(x.lateJ)
        x[code+'A']=score(x.lateJ.where(x.lateFail.eq(0),h))
        x[code+'D']=x[code+'A']-x[code+'J']
    x['diff']=x.LD-x.ED
    cols=['EJ','EA','LJ','LA','ED','LD','diff']
    for key,z in [('main',x),('eligible',x[x.tm<885]),('lateGroup',x[x.tm>=900])]:
        u=z.groupby('u')[cols].mean()
        stat=simulate(u,10,cols)
        for line in stat:
            v=b[(b.test==key)&(b['sample']=='Bills')&(b.measure==line['measure'])&(b.block==10)].iloc[0]
            assert all(abs(line[k]-v[k])<1e-5 for k in ['point','lo','hi'])
        print(key,len(z),len(u),'clipped estimates and bootstrap endpoints verified')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.run,a.source,a.out)
