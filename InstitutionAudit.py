"""Independent numerical verification of the bands plus retrospective time checks."""
from pathlib import Path
import argparse
import pandas as pd,numpy as np
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,required=True)
a=ap.parse_args()
p=x=a.out
read=lambda label:pd.read_csv(p/(label+'.csv'),float_precision='round_trip')
d=read('Cases')
out=[]
for key,g in d[d.median_price.notna()].groupby('issue_type'):
 for minute in [1020,1065,1095,1440]:
  z=g[g.tm<minute].copy()
  v=(z.median_price-z.c)*1000
  z['ge']=abs(v-z.V)-abs(v-z.F)
  z['hybrid']=np.where(z.after,z.gf,z['ge'])
  z['cross']=np.where(z.lost,z['ge'],z.gj)
  out.append(dict(asset=key,minute=minute,n=len(z),dates=z.u.nunique(),**z.groupby('u')[['gj','cross','hybrid','ge']].mean().mean().to_dict()))
a=pd.DataFrame(out)
print(a.round(4).to_string(index=False))
a.to_csv(x/'ClockCutoffs.csv',index=False)
out=[]
for row in read('Bounds').itertuples(index=False):
 z=d[d.panel==row.panel].copy()
 if row.panel=='Extension24':z=d[d.orig==1].copy()
 w=1/z.u.nunique()/z.groupby('u').u.transform('size')
 iv=np.sign(w@z.gj)
 mask=z.lost if row.set=='crossing' else ~z.after
 def worst(t):
  pr=z.raw-iv*np.sign(z.F-z.V)*t*z.dv
  g=(abs(pr-z.V)-abs(pr-z.F)).where(mask,z.gj)
  return iv*(w@g)
 if np.isfinite(row.critical_bp):
  assert worst(row.critical_bp-1.e-5)>0 and worst(row.critical_bp+1.e-5)<0
  out.append([row.panel,row.set,row.critical_bp,worst(row.critical_bp-1.e-5),worst(row.critical_bp),worst(row.critical_bp+1.e-5)])
print('Verified tie boundaries:',len(out))
pd.DataFrame(out,columns=['panel','set','bp','advantage_before','advantage_at','advantage_after']).to_csv(x/'CheckLimits.csv',index=False)
print(d.groupby(['panel']).size().to_dict())
rows=[]
for group,file in [('AllBills24','Bills24'),('Coupons24','Coupons24'),('Coupons23H2','Coupons23H2')]:
    a=pd.read_csv(x.parent/'History'/(file+'_Valuations.csv'),float_precision='round_trip')
    a=a.loc[(a.missing_pre_rows==0)&(a.missing_post_rows==0),['u','m']]
    c=d[d.panel==group].merge(a,on=['u','m'],validate='1:1')
    for key,z in [('all',c),('external',c[c.median_price.notna()])]:
        if z.empty:continue
        row=dict(panel=group,support=key,n=len(z),dates=z.u.nunique(),short=int((~z.after).sum()),lost=int(z.lost.sum()))
        row.update(z.groupby('u')[['g0','gf','gj']].mean().mean().to_dict())
        if key=='external':
            v=(z.median_price-z.c)*1000
            ext=abs(v-z.V)-abs(v-z.F)
            z=z.assign(alt=np.where(z.after,z.gf,ext))
            row['external']=z.groupby('u').alt.mean().mean()
        rows.append(row)
pd.DataFrame(rows).to_csv(x/'Complete.csv',index=False)
