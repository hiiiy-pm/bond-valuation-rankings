"""Optional PU-level reconstruction for matched LTN. Output aggregates only."""
from PairCash import *
from DailySource import reference
from collections import defaultdict

def G(a,stage,price):
    return (a[stage+'V']-price).abs()-(a[stage+'F']-price).abs()
def scopes(z):
    for tag,a in z.groupby('panel'):yield tag,a
    for tag,subset in [('Bills',BASE[:3]),('Dev',BASE[1:3])]:
        t=z[z.panel.isin(subset)]
        if len(t):yield tag,t
def scores(z,early,late,test):
    d=z.copy()
    j=d[test+'J']
    f=d[test+'Fail']==1
    assert j.notna().all()
    d['fail']=f.astype(int)
    for st,n in [(early,'E'),(late,'L')]:
        d[n+'J']=G(d,st,j)
        d[n+'A']=G(d,st,d.H.where(f,j))
        d[n+'D']=d[n+'A']-d[n+'J']
        d[n+'switch']=((d[n+'J']*d[n+'A']<0)&(d[n+'J'].abs()>1.e-6)&(d[n+'A'].abs()>1.e-6)).astype(int)
        d[n+'gap']=abs(d[st+'V']-d[st+'F'])
    d['dJ']=d.LJ-d.EJ
    d['dA']=d.LA-d.EA
    d['diff']=d.LD-d.ED
    d['moved']=(d['diff'].abs()>1e-6).astype(int)
    d['rise']=(d['diff']>1e-6).astype(int)
    d['fall']=(d['diff']< -1e-6).astype(int)
    assert np.allclose(d['diff'],d.dA-d.dJ)
    assert np.allclose(d.loc[~f,'diff'],0)
    return d
cols=['EJ','EA','ED','LJ','LA','LD','dJ','dA','diff','Egap','Lgap']
counts=['fail','Eswitch','Lswitch','moved','rise','fall']
extra=['Eown','Eshort','ageD','horizon','screen','aging','news','combined','nativeEJ','nativeEA']
def break_down(d):
    def contrast(st,test):
        j=d[test+'J']
        m=d.H.where(d[test+'Fail']==1,j)
        return G(d,st,m)-G(d,st,j)
    d['Eown']=contrast('E','early')
    d['Eshort']=contrast('E','short')
    d['ageD']=contrast('Age','late')
    d['nativeEJ']=G(d,'E',d.earlyJ)
    d['nativeEA']=d.nativeEJ+d.Eown
    d['horizon']=d.Eshort-d.Eown
    d['screen']=d.ED-d.Eshort
    d['aging']=d.ageD-d.ED
    d['news']=d.LD-d.ageD
    d['combined']=d.LD-d.Eown
    assert np.allclose(d.combined,d.horizon+d.screen+d.aging+d.news)
    return d
def generate(a,dest):
    series=[];omitted=[]
    ontime=a[a.lateJ.notna()]
    def add(label,g,e='E',l='L',test='late',vol=False,detail=False):
        if not len(g):return
        d=scores(g,e,l,test)
        info=cols
        if detail:
            d=break_down(d)
            info=cols+extra
        ix=['panel','u']
        d['num']=1
        d['w']=d.lateQ if vol else 1.
        d[info]=d[info].mul(d.w,axis=0)
        by=d.groupby(ix)[['num','w']+counts+info].sum()
        by[info]=by[info].div(by.w,axis=0)
        series.append(by.reset_index().assign(test=label))
        if detail:
            for sample,q in scopes(d):
                for m in sorted(q.m.unique()):
                    b=q[q.m!=m]
                    v=b.groupby('u')[cols].mean().mean()
                    omitted.append(dict(sample=sample,test=label,maturity=m,N=len(b),**v.to_dict()))
    r=ontime
    add('main',r,detail=True)
    add('eligible',r[r.tm<885],detail=True)
    add('pre',r[r.tm<900])
    add('lateGroup',r[r.tm>=900],detail=True)
    add('lateReady',r[r.tm.between(900,914)])
    add('latePending',r[r.tm>=915])
    add('noPrior',r[r.ownN==0])
    add('prior',r[r.ownN>0])
    add('activePrior',r[(r.ownN>=3)&(r.ownQ>=30000)])
    add('noNews',r[r.addedN==0])
    add('news',r[r.addedN>0])
    add('newLarge',r[r.newLarge>0])
    add('noLarge',r[r.newLarge==0])
    add('volume',r,vol=True)
    add('full',r,test='all')
    add('mixed',r,test='mixed')
    add('earlyList',r,test='short')
    add('unscreened',r,test='none')
    add('tight',a[a.tightJ.notna()],'E5','L5','tight')
    add('tightCommon',r,'E5','L5','tight')
    add('pathMid',r,'E5','L5','late')
    add('pathReady',r[r.tm<885],'E5','L5','late')
    add('pathLate',r[r.tm>=900],'E5','L5','late')
    add('clockFit',r,'CE','CL')
    add('clockReady',r[r.tm<885],'CE','CL')
    add('event',a[a.eventJ.notna()],'Orig','Event','event')
    add('oldLate',a[a.tm>=900],'E','Orig','old')
    add('oldEarly',a[a.tm<900],'E','Orig','old')
    add('missing',a[a.lateJ.isna()],'E','Orig','old')
    add('lateOldCommon',r[r.tm>=900],'E','Orig','old')
    add('preOldCommon',r[r.tm<900],'E','Orig','old')
    stable=(r.priorN.gt(0)&r.addedN.gt(0)&(r.priorN<=2*r.addedN)&(r.addedN<=2*r.priorN)
            &(r.priorQ<=2*r.addedQ)&(r.addedQ<=2*r.priorQ))
    add('similar',r[stable])
    add('similarEligible',r[stable&(r.tm<885)])
    add('readyL',r[r.tm<915])
    add('activeReady',r[(r.tm<885)&(r.ownN>=3)&(r.ownQ>=30000)])
    add('lateClock',r[r.tm>=900],'CE','CL')
    add('readyTight',r[r.tm<885],'E5','L5','tight')
    add('readyVolume',r[r.tm<885],vol=True)
    add('readyMixed',r[r.tm<885],test='mixed')
    add('readyAll',r[r.tm<885],test='all')
    add('noNewsReady',r[(r.tm<885)&(r.addedN==0)])
    # Isolate the old late trigger on the identical common print window.
    add('allFail',r[r.lateFail==1])
    save(pd.concat(series,ignore_index=True),dest/'PairDaily.csv')
    save(pd.DataFrame(omitted),dest/'PairOmit.csv')
def main(dest,paired,source):
    a=read(paired)
    marks,_=reference(source)
    a=a.merge(marks,on=ID+['code'],how='left',validate='1:1')
    assert a.pu.notna().all() and a.issue_type.eq('LTN').all()
    a['H']=1000*(a.pu-a.c)
    dest.mkdir(exist_ok=True,parents=True)
    generate(a,dest)
    print('Paired scores verified on',len(a),'bill observations',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    main(a.out,a.pairs,a.source)
