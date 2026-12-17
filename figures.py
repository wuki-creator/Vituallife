"""Regenerate publication figures. Real silhouettes come from CTC silver annotations."""
import numpy as np,pandas as pd,io,zipfile
from PIL import Image
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':8.2,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
 'axes.edgecolor':'#879ca1','xtick.color':'#334b57','ytick.color':'#334b57','text.color':'#122d38',
 'axes.labelcolor':'#203c48','xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,
 'axes.titlesize':9.4,'axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})
base=Path('paper');base.mkdir(exist_ok=True)
def save(f,i):
    for e in ('png','svg','pdf'):f.savefig(base/f'Fig{i}.{e}',dpi=325)
    path=base/f'Fig{i}.svg'
    path.write_text('\n'.join(t.rstrip() for t in path.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8')
    f.savefig(f'cache/fig{i}.png',dpi=112);plt.close(f)
def panel(a,i,t):a.set_title(i+'   '+t,loc='left',pad=8)
teal='#00786b';orange='#b65017';blue='#365ca5';gray='#6b7984';red='#a64236'
colors=[orange,teal,blue]
d=pd.read_csv('results/dynamics.csv')
s=pd.read_csv('results/sweep.csv')
power=pd.read_csv('results/spectrum.csv')
f,ax=plt.subplots(2,2,figsize=(7.15,4.88));f.subplots_adjust(left=.107,right=.971,top=.913,bottom=.108,hspace=.65,wspace=.37)
for w,col in zip([.05,.1,.2],colors):
    block=d[(d.period==20)&(d.width==w)].groupby('tick').median(numeric_only=True).tail(40)
    p=power[(power.period==20)&(power.width==w)].groupby('harmonic').input.median()
    lab=f'{100*w:.0f}%'
    ax[0,0].plot(range(1,41),block.u,label=lab,color=col,lw=1.5)
    ax[0,1].plot(p.index,p,'o-',color=col,lw=1.2,ms=3)
    ax[1,0].plot(range(1,41),block.aspect,color=col,lw=1.5)
ax[0,0].legend(ncol=3,fontsize=7.2,loc='upper left',columnspacing=.6,handlelength=1.2,borderpad=.1)
ax[0,0].set(xlim=(1,40),ylim=(-.02,1.18),xlabel='Step within two cycles',ylabel='Input')
ax[0,1].set(xticks=[1,3,5,7,9],xlabel='Harmonic number',ylabel='Fraction of AC power',ylim=(-.04,1.05))
ax[1,0].set(xlabel='Step within two cycles',ylabel='Mean axis ratio',xlim=(1,40))
for T,col,m in zip([16,20,24],[blue,teal,orange],['^','o','s']):
    g=s[s.period==T].groupby('width')
    a=g.median(numeric_only=True)
    ax[1,1].errorbar(a.harmonic,a.aspect_range,yerr=[a.aspect_range-g.aspect_range.min(),g.aspect_range.max()-a.aspect_range],color=col,fmt=m+'-',lw=1,ms=3,label=str(T))
ax[1,1].legend(fontsize=7.5,loc='upper left',ncol=1,borderpad=.05,handlelength=1.5,labelspacing=.25)
ax[1,1].set(xlabel='Higher-harmonic power fraction',ylabel='Axis ratio range',ylim=(0,.08))
for a,k,t in zip(ax.flat,'abcd',['Gaussian width / period','Input spectrum','Simulated deformation','Period in model steps']):panel(a,k,t)
save(f,1)

order=['PhC-C2DH-U373','Fluo-C2DL-MSC','Fluo-N2DH-GOWT1']
seg=pd.read_csv('results/segments.csv')
f,ax=plt.subplots(3,2,figsize=(7.15,4.72),gridspec_kw={'width_ratios':[1,1.2]})
f.subplots_adjust(left=.038,right=.975,top=.905,bottom=.11,hspace=.72,wspace=.37)
for i,(ds,name) in enumerate(zip(order,['U373 cell','MSC cell','GOWT1 nucleus'])):
    r=seg[seg.dataset==ds].sort_values(['length','movie','id','start'],ascending=[False,True,True,True]).iloc[0]
    frames=np.arange(r.start,r.start+r.length)
    crops=[]
    with zipfile.ZipFile('cache/'+ds+'.zip') as z:
        for frame in frames[np.array([0,len(frames)//2,len(frames)-1])]:
            def load(typ,file):
                key=f'{ds}/{r.movie:02d}_{typ}/{file}{frame:03d}.tif'
                return np.asarray(Image.open(io.BytesIO(z.read(key))))
            gt=load('GT/TRA','man_track');st=load('ST/SEG','man_seg')
            label=np.bincount(st[gt==r.id]).argmax()
            assert label>0
            yy,xx=np.where(st==label);crops.append((xx-xx.mean(),yy-yy.mean(),frame))
    a=ax[i,0];size=max(max(np.abs(x).max(),np.abs(y).max()) for x,y,_ in crops)*2.2
    for j,(x,y,frame) in enumerate(crops):
        mask=np.zeros((int(np.ptp(y))+3,int(np.ptp(x))+3))
        mask[np.rint(y-y.min()).astype(int)+1,np.rint(x-x.min()).astype(int)+1]=1
        a.contourf(np.arange(mask.shape[1])-1+x.min()+j*size,np.arange(mask.shape[0])-1+y.min(),mask,[.5,1.5],colors=[colors[i]],alpha=.92)
        a.text(j*size,.57*size,'f'+str(frame),ha='center',va='top',fontsize=7)
    a.set_aspect('equal');a.set_xlim(-size*.54,size*2.54);a.set_ylim(size*.8,-size*.54);a.axis('off')
    panel(a,'ace'[i],name)
    data=pd.read_csv('cache/trajectories.csv')
    t=data[(data['set']==ds)&(data.movie==r.movie)&(data.id==r.id)&(data.frame.isin(frames))].sort_values('frame')
    b=ax[i,1];b.plot(t.frame,t.area/t.area.iloc[0],color=colors[i],lw=1.4);b.set(ylabel='Relative area',xlim=(frames[0],frames[-1]))
    panel(b,'bdf'[i],f'Movie {r.movie}   /   track {r.id}')
    if i==2:b.set_xlabel('Frame')
save(f,2)

t=pd.read_csv('results/forecast.csv')
g=t[t.kernel=='Gaussian'].sort_values(['dataset','endpoint','heldout']).reset_index(drop=True)
f,ax=plt.subplots(1,2,figsize=(7.15,4.55),gridspec_kw={'width_ratios':[1.35,1]})
f.subplots_adjust(left=.181,right=.971,top=.915,bottom=.147,wspace=.43)
a,b=ax
names={'Fluo-C2DL-MSC':'MSC','Fluo-N2DH-GOWT1':'GOWT1','PhC-C2DH-U373':'U373','Islet A':'Islet A','Islet B':'Islet B'}
labs=[]
for j,r in g.iterrows():
    label=names[r.dataset]+' '+({'Area':'area','Eccentricity':'ecc.','Calcium':''}[r.endpoint])+' '+('' if r.heldout=='late' else r.heldout)
    labs.append(label)
    c=teal if r.gain>0 else orange
    a.plot([0,r.gain],[j,j],color=c,lw=1.4);a.scatter(r.gain,j,s=16,color=c,zorder=5)
    a.annotate(f'{r.gain:+.2f}',(r.gain,j),xytext=(4,0),textcoords='offset points',color=c,va='center',size=7,bbox=dict(facecolor='white',edgecolor='none',pad=0.6))
a.set_xscale('symlog',linthresh=1);a.set(xlim=(-900,26),xticks=[-500,-10,-1,0,1,10],xticklabels=['−500','−10','−1','0','1','10'],yticks=range(len(g)),yticklabels=labs,ylim=(13.7,-.8),xlabel='RMSE reduction (%)')
a.axvline(0,color='#8b9ca5',lw=.7,ls=':');a.tick_params(axis='y',length=0,labelsize=7.5)
for k in [3.5,7.5,9.5]:a.axhline(k,color='#d3dde0',lw=.65)
panel(a,'a','Held-out Gaussian filter')
re=pd.read_csv('results/recovery.csv')
keys=['Gaussian','Box','Cosine','Exponential']
n=pd.crosstab(re.known,re.winner).reindex(index=keys,columns=keys,fill_value=0).values
b.imshow(n,cmap='BuGn',vmin=0,vmax=110)
for i in range(4):
 for j in range(4):b.text(j,i,str(n[i,j]),ha='center',va='center',color='white' if n[i,j]>50 else '#345467',fontsize=10)
labs=['Gauss','Box','Cosine','Exp.'];b.set(xticks=range(4),xticklabels=labs,yticks=range(4),yticklabels=labs,xlabel='Selected kernel',ylabel='Known kernel')
b.tick_params(length=0,labelsize=7);panel(b,'b','Synthetic recovery')
save(f,3)
