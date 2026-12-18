"""Generate the article and supplement figures from the numerical results.
Usage from S2_Replication: python PublicationFigures.py --out ../Art [--results ../FRL_results].
When --results is omitted the script reads the reference tables in Reported.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','axes.spines.top':False,
    'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
    'axes.labelcolor':'black','font.size':11,'axes.unicode_minus':True,'text.color':'black',
    'pdf.fonttype':42,'pdf.compression':9,'svg.fonttype':'none','path.simplify':False,'axes.axisbelow':True})
home=Path(__file__).resolve().parent
ink='#151628';indigo='#3431a6';royal='#4643bc';poppy='#cb4023';coral='#eb572a'
sky='#d8def9';peach='#ffdfcd';fog='#efeff3';silver='#c8c8d4';gray='#64657a'
def read(p):return pd.read_csv(p,float_precision='round_trip')
def fig(h):
    g=plt.figure(figsize=(600/72,h/72));g.h=h
    return g
def panel(g,x,y,w,h):
    ax=g.add_axes([x/600,y/g.h,w/600,h/g.h])
    ax.tick_params(axis='both',which='both',length=0,pad=4,labelsize=10.7)
    return ax
def label(g,x,y,s,sz=11,**kw):return g.text(x/600,y/g.h,s,fontsize=sz,va='center',**kw)
def rule(g,x,y,X,Y,col=silver,width=.8):
    g.add_artist(Line2D([x/600,X/600],[y/g.h,Y/g.h],transform=g.transFigure,color=col,lw=width))
def chartid(g,x,y,letter,title):
    label(g,x,y,letter,19,weight='bold')
    label(g,x+22,y-1,title,13.8,weight='bold')
def put(g,name,title):
    g.savefig(out/(name+'.pdf'),metadata={'Title':title,'CreationDate':None,'ModDate':None})
    plt.close(g)
def vals(s):
    return f'{s:.2f}'.replace('-','−')
def side(g,x,y,z,color,mod='s',size=6,wht=False):
    g.add_artist(Line2D([x/600],[y/g.h],marker=mod,ms=size,mec=color,mew=1.35,mfc='white' if wht else color,transform=g.transFigure))
    label(g,x+9,y,z,10.8)
def distribution():
    dates=read(home/'Daily/Summaries/ByDate.csv')
    blocks=read(rt/'Daily/Blocks.csv').query('block==10 and spec=="all"').set_index(['panel','measure'])
    g=fig(364)
    label(g,9,245,'Gain with indicative fallback (A)',12.4,rotation=90,ha='center')
    for j,(tags,x,title,lim,ticks) in enumerate([(['AllBills24','LTN'],42,'Treasury bills',(-36,24),[-30,-15,0,15]),(['Coupons24','NTNF'],341,'Fixed-coupon bonds',(-60,60),[-50,-25,0,25,50])]):
        chartid(g,x-5,350,'ab'[j],title)
        ax=panel(g,x,165,249,164)
        ax.set(xlim=lim,ylim=lim,xticks=ticks,yticks=ticks)
        ax.fill_between([lim[0],0],0,lim[1],color=fog,lw=0,zorder=-3)
        ax.fill_between([0,lim[1]],lim[0],0,color=fog,lw=0,zorder=-3)
        midline=np.array(lim)*.56;ax.plot(midline,midline,ls=(0,(2.5,3)),color='#74748b',lw=.85)
        ax.axhline(0,color=ink,lw=.8);ax.axvline(0,color=ink,lw=.8)
        ax.text(.035,.93,'Reversal',size=11.3,va='center',fontstyle='italic',transform=ax.transAxes)
        ax.text(.97,.06,'Reversal',size=11.3,ha='right',va='center',fontstyle='italic',transform=ax.transAxes)
        ax.text(.98,.87,'Adjusted under both',fontsize=10.6,ha='right',va='center',transform=ax.transAxes)
        ax.text(.019,.055,'Baseline under both',fontsize=10.6,va='center',transform=ax.transAxes)
        ax.set_xlabel('Gain with VWAP fallback (J)',labelpad=2,fontsize=11.5)
        delta=panel(g,x+66,20,134,96)
        delta.set(xlim=((-43,23) if not j else (-50,60)),ylim=(-.60,5.85),yticks=[],xticks=([-40,-20,0,20] if not j else [-50,-25,0,25,50]))
        delta.axvline(0,lw=.83,color=ink);delta.tick_params(axis='x',pad=1)
        delta.axhline(2.62,color=silver,lw=.55)
        for h,(key,color,style,marker,txt) in enumerate(zip(tags,['#007375','#792d82'],['solid','dashed'],['o','D'],['2024','Pooled'])):
            d=dates[(dates.panel==key)&(dates.spec=='all')].sort_values('u')
            n=len(d);qs=d[['gj','ga']].to_numpy();p=qs.mean(axis=0)
            start=np.random.default_rng(1625).integers(n,size=(9999,(n+9)//10),dtype=np.int32)
            z=np.vstack([qs[((b[:,:,None]+np.arange(10))%n).reshape(len(b),-1)[:,:n]].mean(axis=1) for b in np.array_split(start,62)])
            for k,v in enumerate(['gj','ga','shift']):
                vv=z[:,k] if k<2 else z[:,1]-z[:,0]
                val=p[k] if k<2 else p[1]-p[0]
                lo,hi=np.quantile(vv,[.025,.975])
                np.testing.assert_allclose(blocks.loc[key,v][['point','lo','hi']].to_numpy(dtype=float),[val,lo,hi],atol=1e-7)
                y=5.25-3.25*h-k
                xl,xr=delta.get_xlim()
                assert xl<lo<=val<=hi<xr
                delta.plot([lo,hi],[y,y],color=color,lw=1.38,solid_capstyle='round')
                delta.plot([lo,hi],[y,y],ls='none',marker='|',c=color,ms=5.5,mew=1.0)
                delta.plot(val,y,marker=marker,mfc=color if k==2 else 'white',ms=5.2,mec=color,mew=1.1)
                delta.text(-.49,y,txt if k==0 else '',fontsize=10.9,weight='bold',transform=delta.get_yaxis_transform(),va='center')
                delta.text(-.055,y,('J','A','A − J')[k],fontsize=10.8,weight='bold' if k==2 else 'normal',transform=delta.get_yaxis_transform(),va='center',ha='right')
                delta.text(1.34,y,vals(val),weight='bold' if k==2 else 'normal',size=11.2,transform=delta.get_yaxis_transform(),va='center',ha='right')
            # Empirical density contours for orientation. Percentile intervals below use raw draws.
            xg,yg=[np.linspace(a.min()-a.std(),a.max()+a.std(),190) for a in z.T]
            M=np.histogram2d(*z.T,bins=[xg,yg])[0]
            H=gaussian_filter(M,[a.std()*.25/np.diff(e)[0] for a,e in zip(z.T,[xg,yg])],mode='constant')
            v=np.sort(H.ravel())[::-1]
            levels=[v[np.searchsorted(np.cumsum(v)/v.sum(),p0)] for p0 in (.90,.50,.15)]
            X=(xg[1:]+xg[:-1])/2;Y=(yg[1:]+yg[:-1])/2
            ax.contourf(X,Y,H.T,levels=levels+[1.01*H.max()],colors=[mpl.colors.to_rgba(color,f) for f in [.115,.225,.4]],zorder=1)
            ax.contour(X,Y,H.T,levels=levels,colors=[color],linestyles=style,linewidths=[1.25,.9,.7],zorder=2)
            ax.plot(*p,marker=marker,mfc=color,mec='white',mew=1.25,ms=7.8,zorder=5)
            dx,dy=[[(-22,-14),(18,-5)],[(-45,31),(28,-25)]][j][h]
            ax.annotate(txt,xy=p,xytext=(dx,dy),ha='center',va='center',size=11.3,weight='bold',
                arrowprops=dict(arrowstyle='-',color=color,lw=.95,shrinkB=5),zorder=7)
        label(g,x,127,'Gains and paired change',11.3,weight='bold')
        label(g,x+246,127,'95% intervals',10.7,ha='right',fontstyle='italic')
    put(g,'Fig1','How the fallback changes the ranking and the error difference')
def bands(ax,l,h,sign,y,barheight=.56):
    ax.barh(y,h-l,left=l,height=barheight,align='center',color=('#a9b6ff' if sign>0 else '#ffb48a'),edgecolor=(royal if sign>0 else coral),linewidth=.62)
def pathplot():
    g=fig(291)
    path=read(rt/'Daily/PricePath.csv')
    roots=read(rt/'Daily/Paths.csv').query("scope=='all'").set_index('panel')
    label(g,8,191,'Gain per 1,000 (BRL)',11.9,rotation=90,ha='center')
    for i,(x,keys,years,tit,yl,yt) in enumerate([(49,['AllBills24','Development25','Development26','LTN'],['2024','2025','2026','Pooled'],'Treasury bills',(-13.5,5.1),[-12,-9,-6,-3,0,3]),(349,['Coupons23H2','Coupons24','Coupons25','Coupons26','NTNF'],['2023 H2','2024','2025','2026 H1','Pooled'],'Fixed-coupon bonds',(-18,18),[-15,-10,-5,0,5,10,15])]):
        chartid(g,x-6,278,'ab'[i],tit+' in 2024')
        ax=panel(g,x,133,241,124)
        ax.set(xlim=(0,100),ylim=yl,xticks=range(0,101,20),yticks=yt)
        ax.grid(axis='y',color='#e4e3e9',lw=.55)
        ax.axhline(0,color=ink,lw=.95)
        key='Coupons24' if i else 'AllBills24'
        tie=roots.loc[key,'first']*100
        for s in ['all','new']:
            p=path[(path.panel==key)&(path.scope==s)]
            X=p.fraction.to_numpy()*100;Y=p.gain.to_numpy()
            assert min(Y)>=yl[0] and max(Y)<=yl[1]
            if s=='new':ax.plot(X,Y,color=ink,ls=(0,(3.4,2.1)),lw=1.45)
            else:
                k=X.searchsorted(tie);X=np.insert(X,k,tie);Y=np.insert(Y,k,0.)
                for c,color,light in [(Y>=0,indigo,sky),(Y<=0,poppy,peach)]:
                    ax.fill_between(X,Y,0,where=c,color=light,linewidth=0)
                    ax.plot(X,np.where(c,Y,np.nan),lw=2.15,color=color,solid_capstyle='round')
        ax.scatter([tie],[0],color='white',edgecolors='black',s=34,zorder=7,linewidths=1.4)
        ax.annotate(f'{tie:.2f}%',xy=(tie,0),xytext=((tie-16 if i else tie),8.3 if i else -6.8),
                    arrowprops=dict(arrowstyle='-',color=ink,lw=.9,shrinkB=5),ha='center',fontsize=14.0,weight='bold')
        ax.text(96,-11.0 if i else 3.30,'New only',size=10.9,ha='right',style='italic')
        ax.text(96,5.7 if i else -4.05,'All shortfalls',size=11.2,ha='right',weight='bold')
        sp=panel(g,x,26,241,64)
        sp.set(ylim=(-.5,4.5),xlim=(0,100),yticks=[],xticks=[])
        sp.axis('off')
        for j,(k,yr) in enumerate(zip(keys,years)):
            ypos=4-j
            p=roots.loc[k];assert p.crossings in [0,1]
            left=p['first']*100 if p.crossings else 100
            bands(sp,0,left,p.start,ypos,.61)
            if p.crossings:
                bands(sp,left,100,p.end,ypos,.61)
                sp.plot(left,ypos,'o',mfc='white',mec=ink,ms=5.2,mew=.9)
            for start,stop,score in [(0,left,p.start),(left,100,p.end)]:
                if stop-start>=9:
                    sp.text((start+stop)*.5,ypos,'+' if score>0 else '−',fontsize=10.3,color='black',weight='bold',ha='center',va='center')
            sp.text(-2.5,ypos,yr,ha='right',va='center',fontsize=10.7,weight='bold' if k in ['LTN','NTNF'] else 'normal')
        label(g,x,99,'Winner along the full path',11.4,weight='bold')
    label(g,305,10,'Share of the gap from VWAP to the indication (%)',12.3,ha='center')
    side(g,40,10,'Adjusted (+)','#a9b6ff','s',6)
    side(g,518,10,'Baseline (−)','#ffb48a','s',6)
    put(g,'Fig2','Fallback price paths and sample winners')

def training():
    g=fig(424)
    steps=read(rt/'Training/Steps.csv')
    z=read(rt/'Training/Levels.csv')
    names=['Original','Annual','Matched','Twice','Early','Late','Both','Schedule','Recent']
    labels=['Original','Annual','Matched event','Event twice','Matched 14:45','Matched 15:15','Both times','All scheduled','Previous year']
    cutoff=98
    label(g,1,377,'Training records',11.8,weight='bold')
    for j,((group,period,subtitle,n),x) in enumerate(zip([('Daily','2024','2024 bills',2063),('Daily','Pooled','Pooled bills',4795),('Eligible','Pooled','Early qualifiers',1789)],[cutoff,cutoff+172,cutoff+344])):
        b=z[(z.group==group)&(z.period==period)&(z.origin==('L' if j==2 else 'Orig'))].set_index('fit').loc[names]
        assert b.num.eq(n).all()
        chartid(g,x,410,'abc'[j],subtitle)
        label(g,x+22,390,f'{n:,} issue-days',11.0,style='italic')
        ax=panel(g,x,161,155,201)
        ax.set(xlim=(-27,18),ylim=(-.5,8.5),yticks=[],xticks=[-20,-10,0,10])
        ax.axvline(0,c=ink,lw=1.15,zorder=1)
        for q in [-20,-10,10]:ax.axvline(q,c=fog,lw=.8,zorder=-1)
        for k,(row,lbl) in enumerate(zip(b.itertuples(),labels)):
            y=8-k
            if not j:
                ax.text(-.625,y,lbl,transform=ax.get_yaxis_transform(),va='center',ha='left',fontsize=11.5,weight='bold' if k in (0,7) else 'normal')
            l,r=sorted([row.J,row.A])
            if row.J*row.A<0:
                ax.plot([l,r],[y,y],c='#d1d4fa',lw=8.2,solid_capstyle='round',zorder=0)
            ax.plot([l,r],[y,y],c=ink,lw=1.0,zorder=1)
            ax.plot(row.J,y,marker='o',mfc='white',mec=ink,ms=6.4,mew=1.25,zorder=3)
            ax.plot(row.A,y,marker='D',mfc=(indigo if row.A>0 else poppy),mec='white',ms=6.8,mew=.72,zorder=3)
            if k in (0,7):
                ax.text(row.A-2.0 if row.A<0 else -1.65,y+.03,vals(row.A),va='center',ha='right',fontsize=10.3,weight='bold')
        for y in [7.5,6.5,2.5,.5]:ax.axhline(y,c=silver,lw=.5,zorder=-2)
        ax.text(.19,1.04,'Baseline',ha='center',transform=ax.transAxes,fontsize=10.6)
        ax.text(.795,1.04,'Adjusted',ha='center',transform=ax.transAxes,fontsize=10.6)
        count=int((b.J*b.A<0).sum())
        assert count==[4,9,5][j]
        label(g,x+77,130,f'{count} of 9',12.6,ha='center',weight='bold')
        rows=steps[(steps.group==group)&(steps.period==period)&(steps.origin==('L' if j==2 else 'Orig'))&(steps['first']=='Original')&(steps['second']=='Schedule')]
        assert len(rows)==1
        m=rows.iloc[0]
        assert abs(m.A-(b.loc['Schedule','A']-b.loc['Original','A']))<1e-7
        v=panel(g,x+4,57,143,30)
        v.set(xlim=(-1,27),ylim=(-1,1),xticks=[0,10,20],yticks=[])
        v.axvline(0,color=ink,lw=1.0);v.axhline(0,color=silver,lw=.6)
        v.plot([m.ALo,m.AHi],[0,0],lw=2.1,color=indigo,marker='|',ms=9,mew=1.2)
        v.plot(m.A,0,marker='D',mfc=indigo,mec='white',mew=.8,ms=7.4)
        label(g,x+77,95,f'+{m.A:.2f}   [{m.ALo:.2f}, {m.AHi:.2f}]',11.5,ha='center')
    rule(g,0,116,596,116)
    label(g,1,130,'Rows with reversal',11.2,weight='bold')
    label(g,1,97,'Change in A',11.8,weight='bold')
    label(g,1,80,'All scheduled',11.0)
    label(g,1,65,'minus Original',11.0)
    label(g,1,50,'95% interval',10.6,style='italic')
    label(g,344,27,'Gain or change in gain (BRL per 1,000 bills)',11.4,ha='center')
    side(g,23,8,'VWAP (J)',ink,'o',6,True)
    side(g,109,8,'Indication (A) favors baseline',poppy,'D',6)
    side(g,278,8,'Indication (A) favors adjustment',indigo,'D',6)
    rule(g,451,8,466,8,'#d1d4fa',6.3);label(g,476,8,'Ranking reverses',10.8)
    put(g,'Fig3','Training records and the ranking under two fallback prices')
def omitted():
    g=fig(264)
    a=read((rt/'FRL' if (rt/'FRL/path.csv').exists() else rt)/'path.csv')
    cfg=[('Development','Bills, 2025–26',20,[-4,0,4,8,12,16]),('Transfer','Bills, 2024 subset',4,[-9,-6,-3,0,3]),('Coupon','Coupons, 2026 H1',12,[-30,-15,0,15,30,45])]
    for j,((key,title,last,ticks),x) in enumerate(zip(cfg,[39,238,438])):
        chartid(g,x-9,249,'abc'[j],title)
        ax=panel(g,x,100,151,120)
        strip=panel(g,x,34,151,37)
        ax.set(xticks=[],yticks=ticks,xlim=(-.5,last+.5))
        strip.set(xticks=np.linspace(0,last,5),yticks=[2,1,0],yticklabels=['N','H','F'],xlim=(-.5,last+.5),ylim=(-.52,2.52))
        strip.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:.0f}'))
        for h,(mode,col,ls) in enumerate(zip(['original','half','free'],[ink,indigo,poppy],['-',(0,(3,2)),(0,(1,1.5))])):
            d=a[(a.panel==key)&(a['mode']==mode)&(a.k<=last)]
            assert d.k.tolist()==list(range(last+1))
            ax.plot(d.k,d.signed_gap,c=col,ls=ls,lw=1.6,marker=['o','s','D'][h],ms=3.8,mew=.55,mec='white',zorder=6-h)
            v=int(d.loc[d.signed_gap<0,'k'].min())
            assert (d.signed_gap<0).equals(d.k>=v)
            for m in range(last+1):
                strip.bar(m,.72,bottom=2-h-.36,color=peach if d.signed_gap.iat[m]<0 else fog,width=.93,ec='none')
            strip.text(v,2-h,str(v),size=10.8,weight='bold',ha='center',va='center',bbox=dict(facecolor='white',pad=.2,ec='none',boxstyle='round,pad=.065'))
        ax.axhline(0,c=ink,lw=.8)
        ax.margins(y=.1)
        ax.axhspan(ax.get_ylim()[0],0,color='#fef1eb',zorder=-1);ax.grid(axis='y',lw=.56,color=silver)
        label(g,x,84,'First reversal (dates)',10.9,style='italic')
    label(g,8,163,'Lead per 1,000 (BRL)',11.3,rotation=90,ha='center')
    label(g,24,8,'Dates omitted',11.1,weight='bold')
    for x,col,shape,txt in [(164,ink,'o','N   None'),(269,indigo,'s','H   Up to half'),(406,poppy,'D','F   Any recurring subset')]:
        side(g,x,8,txt,col,shape,5.3)
    put(g,'Omission','Omitted dates and changes of winner')
def floors():
    g=fig(248);a=read(rt/'History/Paths.csv');cross=read(rt/'History/Crossings.csv')
    level=read(rt/'History/Floors.csv')
    for i,(key,title,x,end,ticks,lims) in enumerate([('Extension24','Bills, 2024 subset',46,25,[-2,0,2,4],(-2.5,5.85)),('Coupons23H2','Coupons, 2023 H2',347,100,[-10,-5,0,5,10],(-12.5,12.5))]):
        chartid(g,x-7,234,'ab'[i],title)
        ax=panel(g,x,84,243,126)
        ax.set(xlim=(0,end),ylim=lims,yticks=ticks,xticks=np.arange(0,end+.1,20 if i else 5))
        ax.grid(axis='y',c='#dedee5',lw=.65);ax.axhline(0,c=ink,lw=.85)
        ax.axvline(10,c=gray,ls=(0,(2,2)),lw=1.)
        z=a[a.panel==key].sort_values('floor')
        v=z.floor.to_numpy()*100
        new=np.unique(np.r_[np.linspace(0,end,2501),v])
        q=np.interp(-1/np.maximum(new,1e-13),-1/np.maximum(v,1e-13),z.partial)
        ax.step(v,z.gate,where='pre',lw=1.6,c=ink)
        ax.plot(new,q,ls=(0,(3.8,1.8)),c=indigo,lw=1.72)
        s=panel(g,x,28,243,31)
        s.set(xlim=(0,end),ylim=(-.55,1.55),xticks=[],yticks=[1,0],yticklabels=['Full','Partial'])
        for k,rule0 in enumerate(['fallback','partial']):
            val=level[(level.panel==key)&(level.rule==rule0)&(level.floor==.10)]['mean'].iloc[0]
            ax.plot(10,val,marker=['o','D'][k],mfc='white',mec=[ink,indigo][k],mew=1.3,ms=5.5,zorder=8)
            bds=[0]+(cross.loc[(cross.panel==key)&(cross.rule==rule0),'threshold']*100).tolist()+[end]
            for j,(l,h) in enumerate(zip(bds,bds[1:])):
                s.barh(1-k,h-l,left=l,height=.62,color=[fog,coral][j%2],linewidth=0)
            s.plot([10,10],[1-k-.38,1-k+.38],c=ink,lw=1.)
        ax.text(10,1.016,'10%',fontsize=10.8,ha='center',va='bottom',style='italic',transform=ax.get_xaxis_transform())
    label(g,8,147,'Gain per 1,000 (BRL)',11.3,rotation=90,ha='center')
    label(g,111,10,'Minimum share of volume retained (%)',11.6,ha='left')
    side(g,368,10,'Interior reversal',coral,mod='s',size=6)
    put(g,'Floors','Which volume floors overturn the endpoint winner?')
def radii():
    g=fig(252);a=read(rt/'Institution/Radii.csv');b=read(rt/'Institution/Bounds.csv')
    for j,(x,key,title,lim,ticks) in enumerate([(43,'AllBills24','Treasury bills',(-10.8,9.7),[-10,-5,0,5]),(344,'Coupons24','Fixed-coupon bonds',(-38,19.8),[-30,-20,-10,0,10])]):
        chartid(g,x-5,239,'ab'[j],title)
        ax=panel(g,x,58,246,153)
        ax.set(xticks=np.arange(0,2.01,.5),yticks=ticks,ylim=lim,xlim=(0,2))
        ax.grid(axis='y',c='#dedee5',lw=.6)
        for k,(scope,light,col,ls) in enumerate([('any_failure',sky,indigo,'-'),('crossing',peach,poppy,(0,(3.6,1.7)))]):
            h=a[(a.panel==key)&(a['set']==scope)].sort_values('b')
            v=b[(b.panel==key)&(b['set']==scope)].critical_bp.iloc[0]
            assert min(h.low)>=lim[0] and max(h.high)<=lim[1]
            ax.fill_between(h.b,h.low,h.high,color=light,linewidth=0)
            for e in (h.low,h.high):ax.plot(h.b,e,lw=1.55,c=col,ls=ls)
            if 0<v<2:
                ax.plot(v,0,marker='o',mfc='white',mew=1.4,mec=col,ms=6,zorder=7)
                dx,dy=[[(.03,-5.3),(1.42,-3.9)],[(.56,8.6),None]][j][k]
                ax.annotate(f'{v:.4f}',xy=(v,0),xytext=(dx,dy),ha='left',size=12.2,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.1),arrowprops=dict(arrowstyle='-',color=ink,lw=.8,shrinkB=4))
        ax.axhline(0,color=ink,lw=.85);ax.axvline(1,ls=(0,(2,2)),color=gray,lw=.85)
        ax.text(1.9,5.3 if not j else -26,'All shortfalls',size=11.4,ha='right',va='center')
        ax.text(1.9,1.55 if not j else -14.1,'New only',size=10.7,ha='right',va='center')
        if j:
            assert v>2
            ax.text(.05,13.6,f'New only ties at {v:.4f}',fontsize=10.6,style='italic')
    label(g,8,136,'Gain per 1,000 (BRL)',11.5,rotation=90,ha='center')
    label(g,312,24,'Maximum deviation from VWAP in units of prior DV01',12,ha='center')
    put(g,'Bounds','Attainable gain as the price tolerance increases')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--results',type=Path)
    a=parser.parse_args()
    rt=a.results if a.results else home/'Reported'
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    distribution();pathplot();training();omitted();floors();radii()
