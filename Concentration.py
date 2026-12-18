"""Distribution of daily error differences, keeping one point per active date."""
from Figures import (INK, TEAL, RUST, BLUE, SLATE, RULE, GRIDLINE, WIDTH, export, read, np,
                     canvas, label, section, rule, num, guide, marker)
from price_model import day

def swarm(horizontal,sep):
    """Move symbols vertically only. Work in points at final printed width."""
    order=np.argsort(horizontal,kind='stable')
    t=np.asarray(horizontal)[order]
    y=np.zeros(len(t))
    for i,x in enumerate(t):
        first=np.searchsorted(t,x-sep)
        dx=x-t[first:i]
        prev=y[first:i]
        edge=np.sqrt(np.maximum(0,sep**2-dx**2))
        possible=np.r_[0.,prev+edge,prev-edge]
        legal=np.all((possible[:,None]-prev[None,:])**2+dx[None,:]**2>=sep**2-1e-7,axis=1)
        choices=possible[legal]
        y[i]=choices[np.argmin(np.abs(choices))]
    return y[np.argsort(order)]

def plot(root,out,proof=None):
    fig=canvas(6.42)
    tr=lambda x:np.arcsinh(np.asarray(x)/10.)
    ticks=[-100000,-10000,-1000,-100,-10,0,10,100,1000,10000]
    ticklabels=['−100k','−10k','−1k','−100','−10','0','10','100','1k','10k']
    bounds=(-10.65,8.05)
    marker(fig,.028,.97,'s',RUST,4.5)
    label(fig,.05,.97,'Recurring price helps more',8.6,RUST,True)
    marker(fig,.616,.97,'o',TEAL,4.5)
    label(fig,.637,.97,'Nonreturn price helps more',8.6,TEAL,True)
    for i,(k,name) in enumerate([('Development','Bills, 2025–26'),('Transfer','Bills, 2024'),
                                  ('Coupon','Coupon bonds, 2026 H1')]):
        g=read(root/(k+'_ConditionalDraws.csv'))
        g=g[g.mixed==1]
        dates=day(g,g.adverseN-g.adverseA)
        v=dates.to_numpy()
        x=tr(v)
        top=.9-.276*i
        section(fig,top,'ABC'[i],name,f'Nonreturn price helps more on {(v>0).sum()} of {len(v)} dates')
        height=.165
        width=.916
        half=height*fig.get_figheight()*36.
        a=fig.add_axes([.051,top-.213,width,height])
        a.set(ylim=(-half,half),xlim=bounds,yticks=[])
        a.set_xticks(tr(ticks),ticklabels)
        a.grid(axis='x',color=GRIDLINE,lw=.55)
        a.axvline(0,color=INK,lw=.85)
        a.axhline(0,color=GRIDLINE,lw=.52,zorder=0)
        if i<2:a.tick_params(labelbottom=False)
        a.spines['bottom'].set_visible(i==2)
        diameter=3.57
        offsets=swarm(x/(bounds[1]-bounds[0])*WIDTH*width*72,diameter+.40)
        assert np.max(np.abs(offsets))<half-diameter/2
        assert np.all((x>bounds[0])&(x<bounds[1])) and np.all(v!=0)
        for cond,c,m in [(v<0,RUST,'s'),(v>0,TEAL,'o')]:
            a.scatter(x[cond],offsets[cond],fc=c,ec='white',lw=.38,s=diameter**2,
                      marker=m,zorder=3)
        mean,med=v.mean(),np.median(v)
        a.scatter(tr(mean),-half+3.7+(14.4 if i==2 else 0),marker='^',s=33,fc=INK,ec='white',lw=.42,
                  clip_on=False,zorder=5)
        a.scatter(tr(med),-half+3.7,marker='D',s=22,fc='white',ec=INK,lw=.95,
                  clip_on=False,zorder=5)
        if i==0:
            pos=np.argmin(v)
            guide(a,(x[pos],offsets[pos]),(-10.2,half*.765),
                  f'June 29, 2026    {num(v[pos],0)}',RUST,size=8.05)
        marker(fig,.046,top-.172,'^',INK,4.3)
        label(fig,.066,top-.172,'Mean     '+num(mean),8.3,INK,True,bbox=dict(fc='white',ec='none',pad=.2))
        marker(fig,.046,top-.205,'D',INK,4.1,True)
        label(fig,.066,top-.205,'Median  '+num(med),8.3,INK,True,bbox=dict(fc='white',ec='none',pad=.2))
    label(fig,.51,.055,'Difference in error reductions (BRL per 1,000 securities)',8.8,INK,False,'center')
    export(fig,out,'A2',proof)
