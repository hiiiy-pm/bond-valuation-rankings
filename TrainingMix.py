"""Exchange model ingredients for a matched, single-record training contrast."""
from TrainingBlocks import histories,test
from TrainingSource import *
from itertools import product
def mix(dest,paired):
    rows=[]
    a,b,_=histories(paired)
    for yr in (2024,2025,2026):
        xx=test(paired,yr)
        x=xx[xx.kind=='L'].reset_index(drop=True)
        fits=read(dest/('Fits'+str(yr)+'.csv'))
        weights=[];scens=[]
        t=x[ID].copy()
        for n,(spec,tr) in enumerate([('Matched',a),('Late',b)]):
            tr=tr[tr.u<str(yr)+'-01-01'].reset_index(drop=True)
            assert tr.u.max()<x.u.min()
            ref=x[ID].merge(fits[(fits.kind=='L')&(fits.fit==spec)],on=ID,how='left',validate='1:1')
            t['V'+str(n)]=ref.V
            t['D'+str(n)]=ref.F-ref.V
            z=pm.proximity(tr,x)
            weights.append(pm.weights(tr,x,z))
            loc=pm.locations(tr,x)
            scens.append([pm.assemble(tr,x,loc,m,1.,1.) for m in ['pooled','last']])
            del z
        for i,j in product([0,1],repeat=2):
            ds=[]
            for k in range(0,len(x),128):
                sl=slice(k,k+128)
                def median(m):return pm.wm(scens[j][m][sl],weights[i][sl])
                ds.extend((median(1)-median(0))*ar(x.Lcount[sl]>0)*ar(x.dv[sl]))
            t['d'+str(i)+str(j)]=ds
            if i==j:assert abs(t['D'+str(i)]-ds).max()<1e-5
        del weights,scens
        rows.append(t)
        print('Restored all 15:15 corrections',yr,len(x),flush=True)
    save(pd.concat(rows,ignore_index=True),dest/'Swaps.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--paired',type=Path,required=True)
    a=p.parse_args()
    mix(a.out,a.paired)
