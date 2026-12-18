"""Figures 9 to 12 in article order. Plots use server output, not fitted illustrations."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
here=Path(__file__).resolve().parent;old=here.parent/'wave/results';res=here/'results'
out=here/'figures';out.mkdir(exist_ok=True)
tmp=here.parent/'cache/v5';tmp.mkdir(exist_ok=True,parents=True)
ink='#14384d';blue='#4162a2';orange='#b45322';teal='#00776a';gray='#637884';fog='#dee6e8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'axes.labelsize':8.2,
  'axes.titlesize':9.4,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,
  'axes.spines.left':False,'axes.edgecolor':'#acbac1','axes.linewidth':.55,
  'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':7.7,
  'ytick.labelsize':7.7,'xtick.major.size':2,'ytick.major.size':0,'legend.frameon':False,
  'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'coupling'})
def fmt(a,s,axis='y'):
    a.set_title(s,loc='left',pad=8)
    a.set_axisbelow(True)
    a.grid(axis=axis,color=fog,lw=.56)
def export(f,i):
    for ext in ['pdf','png','svg']:f.savefig(out/f'Fig{i}.{ext}',dpi=400)
    f.savefig(tmp/f'{i}.png',dpi=127)
    plt.close(f)
def mark(c,m='o',s=4.5):return Line2D([0],[0],color=c,marker=m,ms=s,lw=0)
def legend(f,handles,names):
    f.legend(handles,names,loc='upper center',bbox_to_anchor=(.53,1.005),ncol=len(handles),fontsize=8,handletextpad=.35,columnspacing=1.45)

f,axes=plt.subplots(2,2,figsize=(7.3,4.48))
f.subplots_adjust(top=.831,bottom=.112,left=.099,right=.975,wspace=.36,hspace=.69)
a,b,c,d=axes.flat
trace=np.load(old/'phenotype.npz')['trace']
lin=np.load(old/'lineages.npz')['tensor'].sum(2).mean(1)
cols=[teal,orange,blue]
lines=[]
for ix,color,ls in zip([0,2,3],cols,['-','--',':']):
    lines+=a.plot(np.arange(1,41),trace[ix,0,:40],color=color,lw=1.65,ls=ls)
    for j,ax in [(1,b),(2,c)]:
        ax.plot(np.arange(61)*4,np.r_[0,lin[ix,:,j]],color=color,lw=1.65,ls=ls)
    g=pd.read_csv(old/'commitment.csv')
    r=g[g.action==['untouched','gain_half','duration_wide','two_lobes'][ix]].groupby('denominator').V.mean()
    d.plot([0,1,2],r.values,color=color,ls=ls,marker='o',ms=4,lw=1.5)
legend(f,lines,['Reference','Wider pulse','Two lobes'])
for ax,s in zip([a,b,c,d],['a   Drive across two cycles','b   Committed descendants','c   Cumulative divisions','d   Changing the transition rule']):fmt(ax,s)
a.set(xlim=(1,40),xticks=[1,10,20,30,40],ylim=(0,.45),xlabel='Model step',ylabel='Input')
for ax,peak in [(b,55),(c,22)]:
    ax.set(xlim=(0,240),xticks=[0,60,120,180,240],ylim=(0,peak),xlabel='Model step',ylabel='Expected count')
d.set(xlim=(-.12,2.12),xticks=[0,1,2],xticklabels=['10','20','40'],xlabel='Transition denominator',ylim=(0,60),ylabel='Expected divisions')
export(f,9)

f,(a,b)=plt.subplots(1,2,figsize=(7.3,2.86))
f.subplots_adjust(top=.76,left=.137,right=.982,bottom=.20,wspace=.64)
m=pd.read_csv(old/'native.csv')
fmt(a,'a   Edge recovery','x')
for y,(h,k,col) in enumerate([(True,'MagCell_auc',orange),(False,'LR_auc',gray),(False,'MagCell(noK)_auc',gray),(False,'MagCell_auc',teal)]):
    v=m.loc[m.hostile==h,k]
    a.scatter(v,y+np.linspace(-.14,.14,8),color=col,s=12,alpha=.44,linewidth=0)
    a.scatter(v.mean(),y,color=col,s=29,edgecolor='white',lw=.55,marker='D',zorder=4)
    a.text(1.075,y,f'{v.mean():.3f}',color=col,va='center',size=7.3,fontweight='bold')
a.axvline(.5,lw=.75,ls=':',color=gray)
a.set(xlim=(.1,1.34),ylim=(-.48,3.48),yticks=range(4),yticklabels=['Radial world','L/R score','Without K','MagCell'],xticks=[.2,.4,.6,.8,1],xlabel='Edge AUROC')
s=pd.read_csv(res/'simulation.csv')
fmt(b,'b   Next-state error','x')
order=['no_drive_term','no_history','no_field','joint']
for off,w,col,sym in [(.1,1,teal,'o'),(-.1,0,blue,'s')]:
    for j,model in enumerate(order):
        v=s[(s.model==model)&(s.coupling==w)].rmse
        b.plot([v.min(),v.max()],[j+off]*2,color=col,lw=1.3)
        b.scatter(v.mean(),j+off,c=col,marker=sym,s=18,zorder=3)
b.set(yticks=range(4),yticklabels=['No drive term','No history','No field','Joint'],xlim=(.006,.027),ylim=(-.48,3.48),xticks=[.01,.015,.02,.025],xlabel='RMSE in synthetic trajectories')
b.xaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
f.legend([mark(ink,'D'),mark(teal),mark(blue,'s')],['a  Mean over seeds','b  Coupled','b  Uncoupled'],ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02),fontsize=8)
export(f,10)

f,(a,b)=plt.subplots(1,2,figsize=(7.3,3.23))
f.subplots_adjust(top=.789,bottom=.166,left=.126,right=.977,wspace=.46)
q=pd.read_csv(res/'images.csv')
legend(f,[mark(ink,'x'),mark(blue,'s'),mark(teal),mark(orange,'^')],['No change','History','Joint','MagCell features'])
for ax,tag,name in [(a,'line','a   Unseen dataset'),(b,'movie','b   Unseen movie')]:
    X=q[q.protocol==tag].pivot(index=['dataset','heldout'],columns='model',values='rmse')
    fmt(ax,name,'x')
    labs=[]
    for i,(key,r) in enumerate(X.iterrows()):
        lab=key[0].split('-')[-1]+(' '+str(key[1]) if key[1] else '')
        labs.append(lab)
        for dy,col,sym,what in [(.24,ink,'x','static'),(.08,blue,'s','phase'),(-.08,teal,'o','joint'),(-.24,orange,'^','MagPhi')]:
            ax.scatter(r[what],i+dy,c=col,marker=sym,s=17,lw=1 if sym=='x' else 0,zorder=3)
    ax.set(yticks=range(len(labs)),yticklabels=labs,ylim=(len(labs)-.45,-.55),xlabel='Next-frame RMSE',xlim=(.025,.235),xticks=[.05,.10,.15,.20])
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))
export(f,11)

f,(a,b)=plt.subplots(1,2,figsize=(7.3,3.1))
f.subplots_adjust(top=.766,bottom=.20,left=.128,right=.978,wspace=.43)
S=pd.read_csv(res/'transfer.csv').query("endpoint=='GR'").pivot(index=['task','seed'],columns='model',values='macro')
R=pd.read_csv(res/'paired.csv').query("endpoint=='GR'").set_index(['task','reference'])
keys=['both','line','drug'];names=['Both','Cell line','Drug']
legend(f,[mark(blue,'s'),mark(orange,'^'),mark(gray,'o')],['Spectral ridge','Field adapter','Ordinary ridge'])
for ax,title in [(a,'a   Five split assignments'),(b,'b   Paired differences')]:
    fmt(ax,title,'x');ax.axvline(0,color=ink,ls='--',lw=.85)
    ax.set(yticks=[0,1,2],yticklabels=names,ylim=(-.53,2.53),xlabel='Joint minus comparator RMSE')
for y,k in enumerate(keys):
    for dy,col,sym,model in [(.23,blue,'s','spectral_ridge'),(0,orange,'^','field'),(-.23,gray,'o','ridge')]:
        t=S.loc[k];delta=t.joint-t[model]
        a.scatter(delta,y+dy+np.linspace(-.055,.055,len(delta)),color=col,marker=sym,s=13,alpha=.88,lw=0)
        row=R.loc[k,model]
        b.plot([row.lo,row.hi],[y+dy,y+dy],lw=1.28,color=col)
        b.scatter(row.delta,y+dy,c=col,marker=sym,s=22,zorder=4,edgecolor='white',linewidth=.45)
for ax in (a,b):
    ax.set(xlim=(-.020,.005),xticks=[-.02,-.01,0])
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))
export(f,12)
print('Figures 9-12 rendered')
