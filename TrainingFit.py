"""Training-support experiment. No test prices or outcomes read while fitting."""
from PairFit import *
from concurrent.futures import ProcessPoolExecutor
CHECK=ROOT/'TrainingChecks'
STAGES=['Annual','Matched','Twice','Early','Late','Both','Schedule','Recent']
def year(work):
    dest,paired,yr=work
    dest.mkdir(exist_ok=True,parents=True)
    tag='AllBills24' if yr==2024 else 'Development'
    data=read(paired/(tag+'_Inputs.csv'))
    x=data[data.u.str.startswith(str(yr))&data.kind.isin(['Orig','E','L'])].reset_index(drop=True)
    raw,snap=previous(paired,yr,str(yr)+'-01-01')
    assert not raw.duplicated(ID).any() and not snap.duplicated(ID+['kind']).any()
    def keys(a):return pd.MultiIndex.from_frame(a[ID])
    keep=keys(raw).intersection(keys(snap[snap.kind=='E'])).intersection(keys(snap[snap.kind=='L']))
    event=raw[keys(raw).isin(keep)].reset_index(drop=True)
    twin=event.loc[event.index.repeat(2)].reset_index(drop=True)
    both=snap[keys(snap).isin(keep)].reset_index(drop=True)
    early=both[both.kind=='E'].reset_index(drop=True)
    late=both[both.kind=='L'].reset_index(drop=True)
    recent=raw[raw.u.str.startswith(str(yr-1))].reset_index(drop=True)
    assert len(event)=={2024:1591,2025:2928,2026:4230}[yr]
    assert keys(event).equals(keys(early)) and keys(event).equals(keys(late)) and keys(twin).equals(keys(both))
    assert both.kind.tolist()==['E','L']*len(keep)
    assert len(snap)=={2024:3658,2025:6659,2026:9545}[yr]
    stages=[raw,event,twin,early,late,both,snap,recent]
    counts=[];ps=[]
    for spec,tr in zip(STAGES,stages):
        assert tr.u.max()<x.u.min()
        info=dict(year=yr,fit=spec,n=len(tr),issues=len(keys(tr).unique()),days=tr.u.nunique(),first=tr.u.min(),last=tr.u.max(),
                  testStart=x.u.min(),meanMinute=tr.tm.mean(),zeroBatch=(tr.batch==0).mean(),medianUnits=tr.volume.median(),meanReturnShare=tr.R.mean())
        counts.append(info)
        if spec=='Annual' or (yr==2024 and spec=='Recent'):
            p=read(paired/(str(yr)+'_EventFit.csv'))
            p=p[p.kind.isin(['Orig','E','L'])&p.panel.eq(tag)].copy()
            assert len(p)==len(x) and set(zip(p.u,p.m,p.kind))==set(zip(x.u,x.m,x.kind))
        else:
            p=price(tr,x)
        p=p[ID+['kind','tm','V','F']].copy()
        p['fit']=spec
        if spec=='Schedule':
            prev=read(paired/(str(yr)+'_ClockFit.csv'))
            prev=prev[prev.panel==tag].copy()
            joint=p.merge(prev,on=ID+['kind'],validate='1:1')
            assert len(joint)==len(prev)==2*len(x)//3
            for c in ['V','F']:assert abs(joint[c+'_x']-joint[c+'_y']).max()<1.e-5
        ps.append(p)
        print(yr,spec,len(tr),len(x),flush=True)
    save(pd.concat(ps,ignore_index=True),dest/('Fits'+str(yr)+'.csv'))
    save(pd.DataFrame(counts),dest/('Roster'+str(yr)+'.csv'))
def run(dest,paired,jobs):
    rec=json.loads((CHECK/'Record.json').read_text('utf8'))
    assert digest(CHECK/'Plan.md')==rec['plan']
    work=[(dest,paired,k) for k in (2024,2025,2026)]
    if jobs==1:
        for job in work:year(job)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:list(ex.map(year,work))
    save(pd.concat([read(dest/('Roster'+str(k)+'.csv')) for k in (2024,2025,2026)],ignore_index=True),dest/'Roster.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--paired',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args()
    run(a.out,a.paired,a.jobs)
