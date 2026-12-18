"""Render the numerical summaries; no model fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

lab=Path(__file__).resolve().parent/'results'
ink='#183547';teal='#00786c';blue='#375ca0';rust='#bc5523';mid='#516977';pale='#e2eaed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':mid,
 'xtick.color':mid,'ytick.color':mid,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':pale,'xtick.major.size':0,'ytick.major.size':0,
 'legend.frameon':False,'pdf.fonttype':42})
f,axs=plt.subplots(2,2,figsize=(12,8.45))
f.subplots_adjust(left=.117,bottom=.126,top=.78,right=.965,wspace=.425,hspace=.68)
f.text(.037,.948,'PHASE REPRESENTATIONS     /     VITUALLIFE     04',fontsize=10,color=teal,fontweight='bold')
f.text(.037,.892,'When does a wave representation help?',fontsize=22,fontweight='bold')
f.text(.037,.853,'Spatial edge recovery, held-out growth responses and simulated population changes',fontsize=11,color=mid)
def base(ax,t,axis='x'):
    ax.set_title(t,loc='left',weight='bold',fontsize=12,pad=12)
    ax.grid(axis=axis,color=pale,lw=.85)
    ax.set_axisbelow(True)
a,b,c,d=axs.flat
base(a,'a    Interaction recovery in simulation')
m=pd.read_csv(lab/'native.csv')
for h,key,color,y in [(False,'MagCell_auc',teal,3),(False,'MagCell(noK)_auc',mid,2),
                     (False,'LR_auc',blue,1),(True,'MagCell_auc',rust,0)]:
    v=m.loc[m.hostile==h,key]
    a.scatter(v,y+np.linspace(-.16,.16,8),s=20,color=color,alpha=.42,lw=0)
    a.scatter(v.mean(),y,s=53,marker='D',color=color,edgecolor='white',lw=.65,zorder=4)
    a.text(1.04,y,f'{v.mean():.3f}',va='center',weight='bold',color=color)
a.axvline(.5,color=mid,ls=':',lw=1)
a.set(yticks=range(4),yticklabels=['Radial world','L/R score','Without K','MagCell'],xlim=(.10,1.2),ylim=(-.42,3.42),xticks=[.2,.4,.6,.8,1],xlabel='Edge AUROC    /    8 seeds per condition')
base(b,'b    Unseen growth responses')
P=pd.read_csv(lab/'drug_paired.csv')
P=P.query("model=='spectral_ridge' and reference=='field' and endpoint=='GR'").set_index('task')
cross=pd.read_csv(lab/'crossed.csv').iloc[0]
for iy,k in enumerate(['both','line','drug']):
    r=P.loc[k];ci=cross if k=='both' else r
    b.plot([ci.lower,ci.upper],[iy]*2,color=blue,lw=2)
    b.scatter(r.delta,iy,s=50,edgecolor='white',color=blue,zorder=4)
    b.text(.0063,iy,f'{r.delta:+.4f}',color=blue,va='center',weight='bold')
b.axvline(0,color=mid,ls='--',lw=1)
b.set(yticks=[0,1,2],yticklabels=['Both','Cell line','Drug'],xlim=(-.021,.013),
      xticks=[-.02,-.01,0],ylim=(-.45,2.45),xlabel='GR macro RMSE difference    /    spectral minus field')
b.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
base(c,'c    Sensitivity to the choice of split','y')
R=pd.read_csv(lab/'repeat.csv').query("endpoint=='GR'").pivot(index=['task','seed'],columns='model',values='macro')
for i,g in enumerate(['drug','line','both']):
    y=R.loc[g];x=np.arange(5)*.08+i-.16
    v=(y.spectral_ridge-y.field).to_numpy()
    c.scatter(x,v,color=np.where(v<0,teal,rust),s=35,zorder=4,edgecolor='white',lw=.5)
    c.plot([i-.22,i+.22],[v.mean()]*2,lw=2,color=ink)
c.axhline(0,ls='--',lw=.9,color=mid)
c.set(xticks=[0,1,2],xticklabels=['Drug','Cell line','Both'],xlim=(-.45,2.45),
      ylim=(-.012,.006),yticks=[-.010,-.005,0,.005],ylabel='GR macro RMSE difference',xlabel='5 assignments per task    /    black line is the mean')
c.yaxis.set_major_formatter(FormatStrFormatter('%+.3f'))
base(d,'d    Simulated divisions can move either way','y')
u=pd.read_csv(lab/'population.csv').pivot(index='seed',columns='width',values='births')
v=u[.20]-u[.05];x=np.arange(1,9)
d.bar(x,v,color=np.where(v<0,teal,rust),width=.60)
for i,j in zip(x,v):d.text(i,j+.45*np.sign(j),str(int(j)),va='bottom' if j>0 else 'top',ha='center',fontsize=9)
d.axhline(0,color=mid,lw=.85)
d.set(ylim=(-11.7,11),yticks=[-10,-5,0,5,10],xticks=x,xlabel='Paired simulation seed    /    mean input matched',ylabel='Divisions at 20% width minus 5%')
f.text(.037,.037,'b   Primary split, paired 95% resampling intervals.     b–c   Negative values favor spectral ridge. Field denotes a metadata adaptation.',fontsize=9,color=mid)
f.text(.037,.015,'d   Counts cover 240 model steps. A simulated division is distinct from an observed change in net growth.',fontsize=9,color=mid)
f.savefig(lab/'summary.png',dpi=175)
f.savefig(lab/'summary.pdf')
f.savefig(lab/'summary.svg')
f.savefig(lab.parent.parent/'cache/inspect_wave.png',dpi=88)
