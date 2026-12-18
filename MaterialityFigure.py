"""Bill-level quote gaps, realized reversal margins and threshold curves."""
from Figures import (INK, TEAL, RUST, BLUE, SLATE, RULE, SOFT, GRIDLINE, WIDTH,
                     export, read, np, canvas, label, section, rule, grid, marker, Line2D)

def plot(root,out,proof=None):
    z=read(root/'Tenor_Margins.csv')
    d=z[(z.arm=='prior')&z.panel.isin(['Transfer','Development'])&z.band.isin(['long','short'])]
    assert (d.money>=0).all() and (d.money<=d.quote_gap+1e-6).all()
    fig=canvas(7.13)
    section(fig,.956,'A','Quote gaps and reversal margins','2024   ·   BRL per 1,000 bills')
    marker(fig,.024,.902,'|',SLATE,9)
    label(fig,.047,.902,'Gap between valuations',8.3,SLATE)
    marker(fig,.374,.902,'s',RUST,3.6)
    marker(fig,.393,.902,'o',BLUE,3.9)
    label(fig,.41,.902,'Smaller winning margin on a reversal',8.3)
    label(fig,.989,.902,'One bar per case',8.1,SLATE,False,'right')
    styles=[('short','Short bills',RUST,(0,(3,1.7)),'s'),('long','Long bills',BLUE,'-','o')]
    a=fig.add_axes([.09,.614,.885,.207])
    current=d[d.panel=='Transfer']
    start=0
    trans=np.log1p
    ticks=[0,1,5,15,50,250,1000]
    a.set_yticks(trans(ticks),[f'{x:,}' for x in ticks])
    a.set(xlim=(-.5,len(current)+3.5),ylim=(0,trans(2500)),xticks=[])
    grid(a)
    for i,(key,tag,c,ls,marker_style) in enumerate(styles):
        rows=current[current.band==key].sort_values(['quote_gap','u','m'])
        x=np.arange(len(rows))+start
        v=rows.money.to_numpy()
        active=v>0
        gaps=trans(rows.quote_gap.to_numpy())
        a.bar(x,gaps,color='#B4C6CE',width=.69,edgecolor='none',zorder=2)
        a.vlines(x[active],0,trans(v[active]),lw=1.38,color=c,zorder=3)
        a.scatter(x[active],trans(v[active]),s=17,c=c,marker=marker_style,ec='white',lw=.43,zorder=5,clip_on=False)
        a.text(np.mean(x),1.105,f'{tag}   ·   {len(rows)} cases',color=c,size=9.1,
               transform=a.get_xaxis_transform(),weight='bold',ha='center',va='center')
        if i==0:
            a.axvline(x[-1]+2.5,lw=.7,c=RULE)
            a.text(np.mean(x),trans(370),f'Maximum gap   {rows.quote_gap.max():.2f}',
                   ha='center',color=c,weight='bold',size=8.5)
        else:
            a.text(x[0]+1,trans(630),f'{(v>50).sum()} reversals\nabove BRL 50',
                   ha='left',color=c,weight='bold',size=8.5)
        start+=len(rows)+4
    a.axhline(trans(50),color=INK,lw=.95,ls=(0,(4,2)),zorder=4)
    label(fig,.53,.584,'Cases ordered by quote gap within each maturity group',8.65,INK,False,'center')

    section(fig,.518,'B','Reversals that exceed a given margin','Share of all comparisons (%)')
    for i,(key,tag,c,ls,shape) in enumerate(styles):
        x=.098+.445*i
        fig.add_artist(Line2D([x,x+.053],[.467,.467],color=c,ls=ls,lw=1.45,transform=fig.transFigure))
        label(fig,x+.065,.467,tag+('   < 60 days' if i==0 else '   > 750 days'),8.5,c,True)
    for j,t in enumerate(['BRL per 1,000 bills','Percentage of the quote gap']):
        label(fig,.307+.462*j,.411,t,9,INK,True,'center')
    for i,(k,tag) in enumerate([('Transfer','2024'),('Development','2025–26')]):
        t=d[d.panel==k]
        bottom=.246-.191*i
        label(fig,.022,bottom+.064,tag,8.75,INK,True,'center',rotation=90)
        for j,col in enumerate(['money','relative']):
            ax=fig.add_axes([.104+.463*j,bottom,.403,.126])
            ax.set(ylim=(-.6,30.8),yticks=[0,10,20,30])
            grid(ax)
            cutoff=50. if j==0 else .5
            convert=trans if j==0 else (lambda x:100*x)
            ax.axvline(convert(cutoff),color=SLATE,lw=.79,ls=(0,(2,2)))
            for key,_,c,ls,shape in styles:
                v=t.loc[t.band==key,col].to_numpy()
                limit=250. if j==0 else 1.
                if j:
                    v=np.minimum(v,1.)
                knots=np.unique(np.r_[0.,v[(v>0.)&(v<limit)],limit])
                rate=(v[:,None]>knots[None,:]).mean(0)*100.
                ax.step(convert(knots),rate,where='post',lw=1.4,color=c,ls=ls,clip_on=False)
                ax.scatter(convert(cutoff),100*(v>cutoff).mean(),s=19,marker=shape,fc=c,
                           ec='white',lw=.51,clip_on=False,zorder=6)
            ticks=[0,1,5,10,50,250] if not j else [0,25,50,75,100]
            ax.set_xticks(trans(ticks) if not j else ticks,list(map(str,ticks)))
            ax.set_xlim(0,convert(limit))
            if j: ax.tick_params(labelleft=False)
            for tick in ax.get_xticklabels():
                if tick.get_text()=='50':
                    tick.set_weight('bold')
                    tick.set_color(INK)
    export(fig,out,4,proof)
