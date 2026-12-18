"""Score and compare training designs on common test dates. No test PU needed."""
from TrainingSource import *
from DataFiles import Folder
from TimingStats import freq
def summarise(df,dest):
    lev=[];steps=[];changes=[]
    for (gr,k),z in df.groupby(['group','origin']):
        for period,sub in [('Pooled',z),*list(z.groupby(z.u.str[:4]))]:
            sub=sub.sort_values('u').copy()
            info=dict(group=gr,origin=k,period=period,days=len(sub),num=sub.num.sum(),fail=sub.fail.sum())
            assert sub.u.is_unique
            def report(target,rows):
                a=np.column_stack([x for idx,vs in rows for x in vs.values()])
                b=freq(len(a),10)@a/len(a)
                means=a.mean(axis=0);lo,hi=np.quantile(b,[.025,.975],axis=0)
                c=0
                for idx,vs in rows:
                    rec=dict(info,**idx)
                    for name in vs:
                        rec[name]=means[c];rec[name+'Lo']=lo[c];rec[name+'Hi']=hi[c];c+=1
                    target.append(rec)
            rows=[]
            for s in PAIRS:
                j=ar(sub[s+'_J']);h=ar(sub[s+'_A'])
                rows.append((dict(fit=s),dict(J=j,A=h,D=h-j)))
            report(lev,rows)
            splits=[]
            for a,b in LINKS:
                j=ar(sub[b+'_J']-sub[a+'_J'])
                h=ar(sub[b+'_A']-sub[a+'_A'])
                bj=ar(sub[a+'To'+b+'_baseJ']);bh=ar(sub[a+'To'+b+'_baseA'])
                splits.append((dict(first=a,second=b),dict(J=j,A=h,D=h-j,baseJ=bj,adjJ=j-bj,baseA=bh,adjA=h-bh,baseD=bh-bj,adjD=h-j-bh+bj)))
            report(steps,splits)
            if k=='L':
                e=df[(df.group==gr)&(df.origin=='E')&df.u.isin(sub.u)].sort_values('u')
                assert np.array_equal(sub[['u','num','fail']],e[['u','num','fail']])
                results={}
                for s in PAIRS:
                    j=ar(sub[s+'_J'])-ar(e[s+'_J'])
                    h=ar(sub[s+'_A'])-ar(e[s+'_A'])
                    results[s]=[j,h,h-j]
                both=[(dict(fit=s),dict(zip(['dJ','dA','gamma'],v))) for s,v in results.items()]
                for a,b in LINKS:
                    both.append((dict(fit=a+'To'+b),dict(zip(['dJ','dA','gamma'],np.array(results[b])-np.array(results[a])))))
                report(changes,both)
    for arr,tab in [(lev,'Levels'),(steps,'Steps'),(changes,'Changes')]:
        save(pd.DataFrame(arr),dest/(tab+'.csv'))
def main(dest,paired,cases,archive):
    with Folder(archive) as z:raw=read(io.BytesIO(z.read('TrainingDaily.csv')))
    cash=aggregate(dest,paired,cases)
    assert raw.columns.is_unique
    pd.testing.assert_frame_equal(cash,raw[cash.columns],check_dtype=False,check_exact=False,atol=1e-5,rtol=1e-8)
    assert raw.notna().all().all()
    summarise(raw,dest)
    z=read(dest/'Levels.csv')
    original=z[(z.group=='Daily')&(z.fit=='Original')&(z.period=='Pooled')].iloc[0]
    assert round(original.J,2)==9.95 and round(original.A,2)==-17.47
    prev=read(paired/'Pairs.csv')
    for tag,gr,spec in [('main','Paired','Original'),('eligible','Eligible','Original'),('clockFit','Paired','Schedule'),('clockReady','Eligible','Schedule')]:
        for te,sm in [('Pooled','Bills'),('2024','AllBills24'),('2025','Development25'),('2026','Development26')]:
            ref=prev[(prev.test==tag)&(prev['sample']==sm)].iloc[0]
            for c in ['E','L']:
                row=z[(z.group==gr)&(z.fit==spec)&(z.period==te)&(z.origin==c)].iloc[0]
                assert row.num==ref.num
                for n in 'JAD':assert abs(row[n]-ref[c+n])<1.e-5
    print('Verified original comparisons and scheduled refits on identical issue-days.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['out','paired','cases']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--archive',type=Path,default=CHECK/'Derived')
    a=p.parse_args();main(a.out,a.paired,a.cases,a.archive)
