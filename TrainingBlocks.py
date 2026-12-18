"""Sensitivity to omitting consecutive blocks of training dates. All fits use past data."""
from TrainingFit import *
import functools
@functools.lru_cache(maxsize=1)
def histories(src):
    raw,snap=previous(src,2026,'2026-01-01')
    keys=lambda a:pd.MultiIndex.from_frame(a[ID])
    shared=keys(raw).intersection(keys(snap[snap.kind=='E'])).intersection(keys(snap[snap.kind=='L']))
    a=raw[keys(raw).isin(shared)].reset_index(drop=True)
    b=snap[(snap.kind=='L')&keys(snap).isin(shared)].reset_index(drop=True)
    assert len(a)==4230 and keys(a).equals(keys(b))
    # The same calendar segments recur in later estimation vintages.
    blocked={}
    for k,g in a.groupby(a.u.str[:4]):
        for j,arr in enumerate(np.array_split(np.sort(g.u.unique()),10)):
            blocked.update({u:j+1 for u in arr})
    return a,b,a.u.map(blocked)
@functools.lru_cache(maxsize=3)
def test(paired,yr):
    x=read(paired/(('AllBills24' if yr==2024 else 'Development')+'_Inputs.csv'))
    x=x[x.u.str.startswith(str(yr))&x.kind.isin(['L','Orig'])].reset_index(drop=True)
    return x
def job(task):
    yr,group,src,dest=task
    a,b,fold=histories(src)
    x=test(src,yr)
    fits=[]
    for k,df in [('Matched',a),('Late',b)]:
        sample=df[(df.u<str(yr)+'-01-01')&(fold!=group)].reset_index(drop=True)
        assert sample.u.max()<x.u.min() and not sample.duplicated(ID).any()
        z=price(sample,x)[ID+['kind','V','F']].copy()
        z['fit']=k;z['omitted']=group;z['training']=len(sample)
        fits.append(z)
    out=dest/('Drop%04d_%02d.csv'%(yr,group))
    save(pd.concat(fits,ignore_index=True),out)
    print(yr,group,len(sample),len(x),flush=True)
def main(src,dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    tasks=[(yr,g,src,dest) for g in range(1,11) for yr in (2026,2025,2024)]
    if jobs==1:
        for t in tasks:job(t)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:list(ex.map(job,tasks))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--paired',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args()
    main(a.paired,a.out,a.jobs)
