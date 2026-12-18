"""Independent gains through a clipped midpoint identity and direct block sampling."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import argparse,hashlib
from itertools import product
import numpy as np,pandas as pd
from DailyStats import simulate
from DailySource import reference
from price_model import read
def gain(v,f,t):
    d=f-v
    return np.sign(d)*np.clip(2*t-v-f,-abs(d),abs(d))
def run(dest,paired,cases,source):
    pu,_=reference(source)
    def array(a):return a.to_numpy(dtype=float)
    fits=pd.concat([read(dest/('Fits%d.csv'%yr)) for yr in [2024,2025,2026]])
    level=read(dest/'Levels.csv')
    seq=read(dest/'Steps.csv')
    swap=read(dest/'Swaps.csv')
    dec=read(dest/'Components.csv')
    roster=read(dest/'Roster.csv')
    assert (roster['last']<roster.testStart).all()
    checks=0
    drop=pd.concat([read(p) for p in sorted(dest.glob('Drop????_??.csv'))])
    omitted=read(dest/'Omissions.csv')
    names=['AllBills24','Development25','Development26']
    key=['u','m']
    pu=pu[pu.code==100000].set_index(key).pu
    main=read(cases)
    own=read(paired/'CashPairs.csv')
    for group,k in [('Daily','Orig'),('Paired','E'),('Paired','L'),('Eligible','E'),('Eligible','L'),('Later','L'),('Later','E')]:
        if k=='Orig':
            a=main[main.panel.isin(names)].copy()
            assert np.allclose(a.b[~a.passed],a.y[~a.passed])
            a['j']=a.b;a['fail']=~a.passed
        else:
            a=own[own.panel.isin(names)&own.lateJ.notna()].copy()
            if group=='Eligible':a=a[a.tm<885].copy()
            if group=='Later':a=a[a.tm>=900].copy()
            a['V']=a[k+'V'];a['F']=a[k+'F'];a['j']=a.lateJ;a['fail']=a.lateFail==1
        a=a.set_index(key).sort_index()
        assert a.index.is_unique and pu.reindex(a.index).notna().all()
        cash=array(a.j)
        ref=np.where(a.fail,array(pu.reindex(a.index)-a.c)*1000,cash)
        def score(p):
            v=array(p.V);f=array(p.F)
            j=gain(v,f,cash);h=gain(v,f,ref)
            assert np.isfinite(h+j).all() and np.all((h==j)|a.fail)
            return pd.DataFrame({'J':j,'A':h,'D':h-j},index=a.index).groupby(level=0).mean()
        def check(g,row,cols,ci):
            nonlocal checks
            sims=simulate(g,10,cols) if ci else []
            for field in cols:
                assert abs(g[field].mean()-row[field])<1.e-5,(field,g[field].mean(),row[field])
                checks+=1
            for t in sims:
                for lim in ['lo','hi']:
                    assert abs(t[lim]-row[t['measure']+lim.title()])<1.e-5
                    checks+=1
        scores={'Original':score(a)}
        for spec,g in fits[fits.kind==k].groupby('fit'):
            scores[spec]=score(g.set_index(key).reindex(a.index))
        for row in level[(level.group==group)&(level.origin==k)].to_dict('records'):
            g=scores[row['fit']]
            if row['period']!='Pooled':g=g[g.index.str.startswith(row['period'])]
            assert len(g)==row['days']
            check(g,row,['J','A','D'],row['period']=='Pooled' and row['fit'] in ['Original','Matched','Schedule','Late'] and group!='Later')
        for row in seq[(seq.group==group)&(seq.origin==k)&(seq.period=='Pooled')].to_dict('records'):
            g=scores[row['second']]-scores[row['first']]
            check(g,row,['J','A','D'],group=='Eligible' and k=='L')
        if k!='E':
            for (spec,seg),part in drop[drop.kind==k].groupby(['fit','omitted']):
                tab=score(part.set_index(key).reindex(a.index))
                for row in omitted[(omitted.group==group)&(omitted.fit==spec)&(omitted.omit==seg)].to_dict('records'):
                    g=tab if row['period']=='Pooled' else tab[tab.index.str.startswith(row['period'])]
                    check(g,row,['J','A','D'],False)
        if k=='L' and group in ['Eligible','Paired']:
            m=swap.set_index(key).reindex(a.index)
            for label,refpx in [('J',cash),('A',ref)]:
                s={}
                for i,j,h in product([0,1],repeat=3):
                    v=array(m['V'+str(i)])
                    s[i,j,h]=gain(v,v+array(m['d'+str(j)+str(h)]),refpx)
                # Evaluate the four admissible orders as explicit paths.
                import collections
                acc=collections.defaultdict(float)
                for order in [(0,1,2),(0,2,1),(1,2,0),(2,1,0)]:
                    code=[0,0,0]
                    for idx in order:
                        start=s[tuple(code)]
                        code[idx]=1
                        acc[idx]+=(s[tuple(code)]-start)/4
                tab=pd.DataFrame({name:acc[q] for q,name in enumerate(['Baseline','Weights','Scenarios'])},index=a.index).groupby(level=0).mean()
                for row in dec[(dec.group==group)&(dec.period=='Pooled')].to_dict('records'):
                    if row['measure'][0]==label and row['measure'][1:] in tab:
                        name=row['measure'][1:]
                        check(tab,{name:row['point'],name+'Lo':row['lo'],name+'Hi':row['hi']},[name],True)
        print(group,k,len(a),len(scores),checks,flush=True)
    print('Verified clipped gains, independent block draws, components and omissions:',checks)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['out','paired','cases','source']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.out,a.paired,a.cases,a.source)
