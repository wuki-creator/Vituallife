"""Publication figures, source tables and vector exports. Run from repo root."""
from pathlib import Path
import numpy as np, pandas as pd, json,os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import vl_convert as vl
from PIL import Image
import io
os.chdir(Path(__file__).resolve().parents[1])
out=Path('extensions/figures');out.mkdir(parents=True,exist_ok=True)
r=Path('extensions/results')
tmp=Path('cache/v3');tmp.mkdir(parents=True,exist_ok=True)
ink='#18384c';sea='#00786e';clay='#bd5421';blue='#3f5faa';light='#dfe9ea'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.35,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#82949c','axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'legend.frameon':False,'xtick.major.size':2.3,'ytick.major.size':2.3,'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'pulse-3','axes.titlesize':9.4,'axes.titleweight':'bold'})
def cap(a,k,h):
    a.set_title(k+'   '+h,loc='left',pad=8)
    a.set_axisbelow(True);a.grid(axis='y',color=light,lw=.55)
def save(f,i):
    for e in ['svg','pdf','png']:f.savefig(out/f'Fig{i}.{e}',dpi=360,facecolor='white')
    f.savefig(tmp/f'fig{i}.png',dpi=122);plt.close(f)
def vega(spec,i):
    spec['$schema']='https://vega.github.io/schema/vega-lite/v5.json'
    spec['config']={'font':'Arial','view':{'stroke':None},'background':'white',
      'axis':{'labelFontSize':13,'titleFontSize':13,'titleFontWeight':'normal','titleColor':ink,'labelColor':ink,'domain':False,'ticks':False,'grid':False,'labelPadding':7,'titlePadding':10},
      'title':{'fontSize':16,'fontWeight':'bold','anchor':'start','color':ink,'offset':11}}
    (out/f'Fig{i}.vl.json').write_text(json.dumps(spec,indent=1),encoding='utf8')
    (out/f'Fig{i}.svg').write_text(vl.vegalite_to_svg(spec),encoding='utf8')
    (out/f'Fig{i}.pdf').write_bytes(vl.vegalite_to_pdf(spec))
    (out/f'Fig{i}.png').write_bytes(vl.vegalite_to_png(spec,scale=3.25))
    (tmp/f'fig{i}.png').write_bytes(vl.vegalite_to_png(spec,scale=1.05))
d=pd.read_csv(r/'response.csv')
c=pd.read_csv(r/'controls.csv')
f,ax=plt.subplots(2,2,figsize=(7.16,4.85))
f.subplots_adjust(top=.85,right=.978,left=.112,bottom=.108,hspace=.61,wspace=.38)
for a,tag,col,mark in [('FixedMean','Fixed mean',sea,'o'),('FixedPeak','Fixed peak',clay,'D')]:
    m=d[d.arm==a].groupby('width')
    for panel,y in zip(ax.flat,['peak','dose','activity_range','aspect_range']):
        v=m[y].median()
        panel.errorbar(100*v.index,v,yerr=[v-m[y].min(),m[y].max()-v],fmt=mark+'-',ms=3.8,lw=1.35,capsize=2,color=col,label=tag)
        panel.set(xticks=[5,10,15,20],xlim=(4.5,20.5))
for x,k,ti,lab,y in zip(ax.flat,'abcd',['Pulse height','Mean input per step','Activity excursion','Deformation excursion'],['Maximum input','Mean input','Activity range','Axis ratio range'],['peak','dose','activity_range','aspect_range']):
    cap(x,k,ti);x.set_ylabel(lab);x.set_ylim(0,1.12*d[d.arm.str.startswith('Fixed')][y].max())
for a in ax[1]:a.set_xlabel('Width / period (%)')
f.legend(handles=[Line2D([0],[0],color=sea,marker='o',label='Fixed mean input',ms=4),Line2D([0],[0],color=clay,marker='D',label='Fixed peak input',ms=4)],loc='upper center',ncol=2,bbox_to_anchor=(.54,1),columnspacing=2.3)
save(f,4)

f,ax=plt.subplots(2,2,figsize=(7.16,4.9))
f.subplots_adjust(top=.855,right=.97,left=.11,bottom=.112,hspace=.62,wspace=.4)
for arn,col,ls in [('Forward',sea,'-'),('Reverse',clay,'--')]:
    v=c[c.arm==arn].groupby('tick').median(numeric_only=True).tail(20)
    u=v.u.to_numpy(); t=np.arange(1,21)
    ax[0,0].plot(t,u,ls,color=col,lw=1.6,marker='o',ms=2.3,label=arn)
    X=np.fft.rfft(u-u.mean());power=np.abs(X)**2;power[1:-1]*=2
    p=100*power[1:]/power.sum()
    ax[0,1].bar(np.arange(1,11)+(-.18 if arn=='Forward' else .18),p,width=.34,color=col)
    ax[1,0].plot(t,v.aspect,ls,color=col,lw=1.7)
    for a in ax[:,0]:a.set(xlabel='Step in final cycle',xticks=[1,5,10,15,20],xlim=(.5,20.5))
panel=ax[1,1]
a=d[d.arm.isin(['Forward','Reverse'])].pivot(index='seed',columns='arm',values='aspect_range')
for j,(_,row) in enumerate(a.iterrows()):
    xy=np.array([0,1])+.018*(j-3.5)
    panel.plot(xy,[row.Forward,row.Reverse],lw=.8,color='#81969e')
    panel.scatter(xy,[row.Forward,row.Reverse],c=[sea,clay],s=15,zorder=3,edgecolors='white',linewidth=.4)
for x,k,color in [(0,'Forward',sea),(1,'Reverse',clay)]:
    panel.text(x,a[k].max()+.00115,f'{a[k].median():.4f}',ha='center',color=color,weight='bold',size=8.6)
panel.set(xticks=[0,1],xticklabels=['Forward','Reverse'],xlim=(-.38,1.38),ylim=(.055,.077),yticks=[.056,.062,.068,.074])
ax[0,1].set(xticks=[1,3,5,7,9],xlabel='Harmonic number',ylim=(0,53))
for a,k,title,yl in zip(ax.flat,'abcd',['Input order','Matched power spectra','Shape within a cycle','Paired runs'],['Input','AC power (%)','Mean axis ratio','Axis ratio range']):
    cap(a,k,title);a.set_ylabel(yl)
f.legend(*ax[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,1),ncol=2)
save(f,5)

s=pd.read_csv('results/sweep.csv')
lags=s.groupby(['period','width'])[['activity_lag','aspect_lag']].median().reset_index()
lags.to_csv(r/'phase_medians.csv',index=False)
def lagpanel(y,tag,top,scheme):
    values=[dict(width=f'{100*v.width:g}',period=str(int(v.period)),v=round(100*getattr(v,y),3)) for v in lags.itertuples()]
    return {'width':620,'height':123,'title':tag,'data':{'values':values},
     'encoding':{'x':{'field':'width','type':'ordinal','sort':['5','7.5','10','12.5','15','17.5','20'],'axis':{'title':'Width / period (%)','labelAngle':0}},
                 'y':{'field':'period','type':'ordinal','axis':{'title':'Period (steps)'}}},
     'layer':[{'mark':{'type':'rect','stroke':'white','strokeWidth':2},'encoding':{'color':{'field':'v','type':'quantitative','scale':{'domain':[0,top],'range':scheme},'legend':None}}},
              {'mark':{'type':'text','fontWeight':'bold','fontSize':14},'encoding':{'text':{'field':'v','type':'quantitative','format':'.2f'},'color':{'condition':{'test':'datum.v > '+str(.55*top),'value':'#ffffff'},'value':ink}}}]}
vega({'vconcat':[lagpanel('activity_lag','a    Activity lag (% of a cycle)',1.2,['#f8fcff','#1e4b91']),lagpanel('aspect_lag','b    Axis ratio lag (% of a cycle)',30,['#f1fff8','#096456'])],'spacing':22,'resolve':{'scale':{'color':'independent'}}},6)

h=pd.read_csv(r/'heterogeneity.csv')
f,ax=plt.subplots(1,2,figsize=(7.16,3.38))
f.subplots_adjust(left=.101,right=.965,top=.763,bottom=.178,wspace=.29)
for k,co,ls in [('Islet A',blue,'-'),('Islet B',clay,'--'),('Model',sea,'-')]:
    for a,y in zip(ax,['duty','corr']):
        for j,(seed,b) in enumerate(h[h.group==k].groupby('seed')):
            x=np.sort(b[y].values);percent=np.arange(1,len(x)+1)/len(x)
            a.step(np.r_[x[0],x],np.r_[0,percent],where='post',color=co,ls=ls,lw=1.5 if seed==0 else 1.0,alpha=1 if seed==0 else .55)
        a.set(ylim=(-.02,1.04),yticks=[0,.25,.5,.75,1])
cap(ax[0],'a','Time above half range');cap(ax[1],'b','Synchrony with other traces')
ax[0].text(.35,.09,'Model duty = 0.20',color=sea,fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=.5))
ax[1].text(.28,.84,'Model median\nr = 0.99946',color=sea,fontsize=8)
ax[0].set(ylabel='Cumulative fraction of traces',xlabel='Duty fraction',xlim=(-.015,max(.65,h.duty.max()+.02)))
ax[1].set(xlabel='Leave-one-out correlation',xlim=(min(.25,h['corr'].min()-.03),1.02))
f.legend(handles=[Line2D([0],[0],color=color,label=tag,ls=style) for color,tag,style in [(blue,'Islet A (50 traces)','-'),(clay,'Islet B (25 traces)','--'),(sea,'Model (8 runs)','-')]],loc='upper center',bbox_to_anchor=(.53,1),ncol=3)
save(f,7)

t=pd.read_csv('results/forecast.csv');z=pd.read_csv('results/ridge.csv')
order=['PhC-C2DH-U373','Fluo-N2DH-GOWT1','Fluo-C2DL-MSC','Islet A','Islet B']
names=['U373','GOWT1','MSC','Islet A','Islet B']
labels=['Gaussian','Exponential','Cosine','Box','Gauss + ridge']
vals=[];labs=[]
for ds,name in zip(order,names):
    for (e,fold),g in t[t.dataset==ds].groupby(['endpoint','heldout']):
        text=name+'   '+({'Area':'area','Eccentricity':'ecc.','Calcium':'fluorescence'}[e])+('   '+fold if fold!='late' else '')
        labs.append(text)
        ridge=z[(z.dataset==ds)&(z.endpoint==e)&(z.heldout==fold)&(z.kernel=='Gaussian')].gain.iloc[0]
        for lab in labels:
            gain=ridge if lab==labels[-1] else g[g.kernel==lab].gain.iloc[0]
            vals.append(dict(task=text,kernel=lab,value=float(gain),mark=f'{gain:+.2f}' if abs(gain)>=.005 else f'{gain:+.4f}'))
spec={'data':{'values':vals},'width':525,'height':368,'title':'Held-out RMSE reduction relative to the matched baseline (%)',
      'encoding':{'x':{'field':'kernel','type':'ordinal','sort':labels,'axis':{'title':None,'orient':'top','labelAngle':0}},
                  'y':{'field':'task','type':'ordinal','sort':labs,'axis':{'title':None}}},
      'layer':[{'mark':{'type':'rect','stroke':'#ffffff','strokeWidth':2},'encoding':{'color':{'field':'value','type':'quantitative','scale':{'domain':[-2,0,2],'range':['#a84420','#f8f9f7','#00786b'],'interpolate':'rgb','clamp':True},'legend':None}}},
               {'mark':{'type':'text','fontSize':12.5},'encoding':{'text':{'field':'mark','type':'nominal'},'color':{'condition':{'test':'abs(datum.value)>1.27','value':'white'},'value':ink}}}]}
vega(spec,8)
print('Exported five PNG, PDF and SVG figures.')
