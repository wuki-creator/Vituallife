"""Render Figs 15 and 16 from aggregate scores, with no per-target outcomes."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
tables = root/'results'
out = root/'figures'
out.mkdir(exist_ok=True)
s = pd.read_csv(tables/'summary.csv').set_index(['case','method'])
p = pd.read_csv(tables/'paired.csv').set_index(['case','method','reference','metric'])
ink, grey, teal, amber, wash = '#172F42','#536671','#006F68','#B64D22','#EFF4F5'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'text.color':ink,
                     'axes.labelcolor':ink,'axes.edgecolor':'#A7B5BD','xtick.color':grey,
                     'ytick.color':ink,'axes.spines.left':False,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.linewidth':.65,'xtick.major.size':2.4,
                     'ytick.major.size':0,'pdf.fonttype':42,'svg.fonttype':'none'})


def save(fig, no):
    for ext in ['png','pdf','svg']:
        fig.savefig(out/f'Fig{no}.{ext}',dpi=500,facecolor='white')
    plt.close(fig)


def heading(fig,x,y,letter,title):
    fig.text(x,y,letter,fontsize=11.4,weight='bold',va='baseline')
    fig.text(x+.033,y,title,weight='bold',fontsize=9.5,va='baseline')


def guide(ax,n):
    ax.set_ylim(-.5,n-.5)
    for i in range(0,n,2):
        ax.axhspan(n-1-i-.5,n-1-i+.5,color=wash,zorder=0,linewidth=0)
    ax.set_yticks([])
    ax.tick_params(axis='x',labelsize=7.7)


def whisker(ax,score,y,color,marker='o',scale=1):
    ax.plot([scale*score.low,scale*score.high],[y,y],lw=1.55,color=color,solid_capstyle='round')
    ax.plot(scale*score.delta,y,marker,ms=5,color=color,mec='white',mew=.6)


def panel():
    fig=plt.figure(figsize=(7.15,4.67))
    heading(fig,.003,.947,'a','Centre-adjusted correlation across held-out perturbations')
    rowkeys=['adamson','norman','k562','rpe1','rpe1_shared','rpe1_transfer']
    names=['Adamson','Norman','K562','RPE1','RPE1 shared','K562 → RPE1']
    axes=fig.add_axes([.035,.543,.569,.323])
    guide(axes,6)
    axes.set_xlim(0,1)
    axes.set_axis_off()
    pos=[.005,.437,.619,.805,.987]
    for j,(x,t) in enumerate(zip(pos,['Screen','n','MagAOP','Bands','Shared'])):
        axes.text(x,5.86,t,weight='bold',ha='right' if j else 'left',va='center',fontsize=8.1)
    a=fig.add_axes([.633,.543,.345,.323])
    guide(a,6)
    a.set_xlim(-.036,.036)
    a.set_xticks([-.03,-.015,0,.015,.03],['−.030','−.015','0','.015','.030'])
    a.axvline(0,color='#667987',ls='--',lw=.75,zorder=1)
    a.set_title('Shared minus MagAOP',fontsize=8.6,weight='bold',pad=4)
    for i,(c,t) in enumerate(zip(rowkeys,names)):
        texts=[t,f'{s.loc[(c,"mag"),"n"]:,.0f}']
        texts += [f'{s.loc[(c,m),"centered_pearson"]:.4f}' for m in ['mag','bands','shared']]
        for j,(x,v) in enumerate(zip(pos,texts)):
            axes.text(x,5-i,v,ha='right' if j else 'left',va='center',fontsize=8.4,
                      color=teal if j==4 else ink)
        whisker(a,p.loc[(c,'shared','mag','centered_pearson')],5-i,teal)
    heading(fig,.003,.405,'b','K562 → RPE1 with labelled RPE1 training examples')
    models=['mag','fusion','bands','scalar','svd_only']
    labels=['MagAOP-Cell','Convex blend','Bands','Global coefficients','SVD only']
    c='rpe1_transfer'
    for i,(metric,t,lim,xt,txt,col) in enumerate([
        ('centered_pearson','Change in cPCC (×1,000)',(-1.3,5.0),[-1,0,1,2,3,4,5],None,teal),
        ('pds','Change in PDS (×1,000)',(-.8,16.6),[0,4,8,12,16],None,amber)]):
        ax=fig.add_axes([.256+i*.395,.066,.33,.254])
        guide(ax,5)
        ax.set_xlim(*lim)
        ax.set_xticks(xt)
        ax.axvline(0,ls='--',color='#627684',lw=.75,zorder=1)
        ax.set_title(t,fontsize=8.6,weight='bold',pad=5)
        if i==0:
            ax.set_yticks(range(4,-1,-1),labels,fontsize=8.2)
        for j,m in enumerate(models):
            whisker(ax,p.loc[(c,'shared',m,metric)],4-j,col,'s' if i else 'o',1000)
    save(fig,15)


def transfer():
    fig=plt.figure(figsize=(7.15,4.85))
    heading(fig,.003,.95,'a','No destination labels and no source response for the test target')
    cases=['double_k562_rpe1','double_rpe1_k562']
    labels=['MagAOP-Cell','Wave','Convex blend','Bands','Shared']
    models=['mag','wave','fusion','bands','shared']
    cols=[.233,.64]
    for i,(ds,title) in enumerate(zip(cases,['K562 → RPE1','RPE1 → K562'])):
        ax=fig.add_axes([cols[i],.604,.34,.24])
        guide(ax,5)
        ax.set_title(title,pad=6,fontsize=9,weight='bold')
        ax.set_xlim(.054,.156)
        ax.set_xticks([.06,.09,.12,.15])
        if i==0:
            ax.set_yticks(range(4,-1,-1),labels,fontsize=8.3)
        for j,m in enumerate(models):
            x=s.loc[(ds,m),'contrast']
            y=s.loc[(ds,m+'_map'),'contrast']
            ax.plot([x,y],[4-j]*2,lw=1.45,color='#8499A2')
            ax.plot(x,4-j,'o',ms=5,mfc='white',mec=ink,mew=1.15)
            ax.plot(y,4-j,'s',ms=5,mfc=teal,mec='white',mew=.6)
            ax.text(x-.0035,4-j,f'{x:.3f}',ha='right',va='center',fontsize=7.0)
            ax.text(y+.0035,4-j,f'{y:.3f}',ha='left',va='center',fontsize=7.0,color=teal)
    fig.text(.19,.505,'Perturbation contrast',fontsize=8.5,weight='bold')
    fig.text(.49,.505,'○   Direct transfer',fontsize=8.5,color=ink)
    fig.text(.72,.505,'■   Control map',fontsize=8.5,color=teal)
    heading(fig,.003,.414,'b','Gain in contrast relative to each reference')
    comparisons=[('shared_map','mag'),('shared_map','mag_map'),('shared_hold','mag_hold'),
                 ('shared_map','shared_shuffle'),('copy_map','copy')]
    labs=['Shared + map vs MagAOP','Both mapped','Test anchors excluded',
          'Matched vs shuffled','Measured source + map vs copy']
    for i,ds in enumerate(cases):
        ax=fig.add_axes([.391+.32*i,.074,.27,.258])
        guide(ax,5)
        ax.set_xlim(-.012,.083)
        ax.set_xticks([0,.04,.08])
        ax.axvline(0,color='#64747D',ls='--',lw=.8,zorder=1)
        ax.set_title(['K562 → RPE1','RPE1 → K562'][i],fontsize=8.7,weight='bold',pad=5)
        if i==0:
            ax.set_yticks(range(4,-1,-1),labs,fontsize=8.05)
        for j,(a,b) in enumerate(comparisons):
            k=ds if j<4 else ds.replace('double','known')
            whisker(ax,p.loc[(k,a,b,'contrast')],4-j,teal if j<4 else amber,
                    'o' if j<4 else 'D')
    save(fig,16)


if __name__=='__main__':
    panel()
    transfer()
