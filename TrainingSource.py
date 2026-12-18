"""Rebuild aggregates with lawful PU archive or audit cash gains without it."""
from TrainingFit import *
from DailySource import reference,BASE
PAIRS=['Original']+STAGES
PATH=['Original','Annual','Matched','Twice','Both','Schedule']
LINKS=list(zip(PATH,PATH[1:]))+[('Original','Schedule'),('Annual','Schedule'),('Matched','Both'),('Matched','Early'),('Matched','Late'),('Annual','Recent'),('Early','Late'),('Original','Recent')]
def levels(dest,paired,cases,source=None):
    prices=pd.concat([read(dest/('Fits'+str(k)+'.csv')) for k in (2024,2025,2026)],ignore_index=True)
    actual=read(cases)
    actual=actual[actual.panel.isin(BASE[:3])].copy()
    p=read(paired/'CashPairs.csv')
    p=p[p.panel.isin(BASE[:3])&p.lateJ.notna()].copy()
    assert len(actual)==4795 and len(p)==3067
    if source is not None:
        mark,_=reference(source)
        mark=mark[mark.issue_type=='LTN'][ID+['pu']]
    for origin in ['Orig','E','L']:
        if origin=='Orig':
            a=actual[ID+['tm','c','b','V','F','passed']].copy()
            a['j']=a.b
            a['fail']=(~a.passed).astype(int)
        else:
            a=p[ID+['tm','c']].copy()
            a['V']=p[origin+'V'];a['F']=p[origin+'F']
            a['j']=p.lateJ;a['fail']=p.lateFail.astype(int)
        a=a.reset_index(drop=True)
        if source is not None:
            a=a.merge(mark,on=ID,how='left',validate='1:1')
            assert a.pu.notna().all()
            a['h']=np.where(a.fail==1,1000*(a.pu-a.c),a.j)
        assert a.fail.sum()==(2598 if origin=='Orig' else 2596)
        assert not a.duplicated(ID).any()
        tmp=prices[prices.kind==origin]
        z={'Original':(ar(a.V),ar(a.F-a.V))}
        for k in STAGES:
            sub=tmp[tmp.fit==k]
            b=a[ID].merge(sub,on=ID,how='left',validate='1:1')
            assert b.V.notna().all() and b.F.notna().all()
            if origin=='Orig':assert (a.tm==b.tm).all()
            else:
                assert (b.tm==(884 if origin=='E' else 914)).all()
                if k=='Schedule':
                    assert np.max(abs(ar(b.V)-ar(p['C'+origin+'V'])))<1.e-5
                    assert np.max(abs(ar(b.F)-ar(p['C'+origin+'F'])))<1.e-5
            z[k]=(ar(b.V),ar(b.F-b.V))
        assert abs(z['Annual'][1]-z['Original'][1]).max()<1.e-5
        assert abs(z['Annual'][0]-z['Original'][0])[a.u.str.startswith('2024')].max()<1.e-5
        yield origin,a,z

def aggregate(dest,paired,cases,source=None):
    rows=[]
    for origin,a,z in levels(dest,paired,cases,source):
        fields={'J':ar(a.j)}
        if source is not None:fields['A']=ar(a.h)
        frames=[]
        def scores(v,d):
            return {name:abs(v-y)-abs(v+d-y) for name,y in fields.items()}
        fits={s:scores(*z[s]) for s in PAIRS}
        for k in PAIRS:
            for n,val in fits[k].items():
                frames.append(pd.Series(val,name=k+'_'+n))
        for old,new in LINKS:
            a0,d0=z[old];a1,d1=z[new]
            v1=scores(a1,d0);v2=scores(a0,d1)
            for n in fields:
                base=.5*((v1[n]-fits[old][n])+(fits[new][n]-v2[n]))
                frames.append(pd.Series(base,name=old+'To'+new+'_base'+n))
        t=pd.concat([a[['u','fail']],*frames],axis=1)
        t['num']=1
        for group,sel in [('Daily',np.ones(len(a),bool))] if origin=='Orig' else [('Paired',np.ones(len(a),bool)),('Eligible',a.tm<885),('Later',a.tm>=900)]:
            q=t[sel].copy()
            ag={c:('sum' if c in ['num','fail'] else 'mean') for c in q.columns if c!='u'}
            by=q.groupby('u',as_index=False).agg(ag)
            by.insert(0,'origin',origin)
            by.insert(0,'group',group)
            assert by.num.sum()==dict(Daily=4795,Paired=3067,Eligible=1789,Later=1259)[group]
            rows.append(by)
    return pd.concat(rows,ignore_index=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['out','paired','cases','source']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    save(aggregate(a.out,a.paired,a.cases,a.source),a.out/'TrainingDaily.csv')
