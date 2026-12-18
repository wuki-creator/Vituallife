"""Figure 13. Run from any directory after compare.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

base = Path(__file__).resolve().parent
s = pd.read_csv(base/'results/summary.csv').set_index(['case','method'])
p = pd.read_csv(base/'results/paired.csv').set_index(['case','method','reference','metric'])
out = base/'figures'
out.mkdir(exist_ok=True)
ink, grey, teal, orange = '#182F42', '#546673', '#05766E', '#BB532D'
mpl.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8.5, 'text.color':ink,
                     'axes.labelcolor':ink, 'xtick.color':grey, 'ytick.color':ink,
                     'pdf.fonttype':42, 'svg.fonttype':'none', 'axes.linewidth':.6,
                     'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
                     'axes.edgecolor':'#94A5AF', 'xtick.major.size':2.5, 'ytick.major.size':0})
fig = plt.figure(figsize=(7.15, 4.8))
cases = ['adamson','norman','k562','rpe1','rpe1_shared','rpe1_transfer']
labels = ['Adamson', 'Norman', 'K562', 'RPE1', 'RPE1 shared', 'K562 → RPE1']
metric = 'centered_pearson'
ax = fig.add_axes([.036,.568,.54,.34])
ax.set(xlim=(0,1), ylim=(-.5,5.5))
ax.axis('off')
for x,label in zip([0,.445,.701,.975],['Screen','n','MagAOP','Fusion']):
    ax.text(x,5.86,label,ha='right' if x else 'left',va='center',weight='bold',fontsize=8.6)
for i,(ds,label) in enumerate(zip(cases,labels)):
    if i%2==0:
        ax.axhspan(5-i-.5,5-i+.5,color='#F0F5F6',lw=0)
    a,b = s.loc[(ds,'mag')],s.loc[(ds,'fusion')]
    for x,txt in zip([0,.445,.701,.975],[label, f'{a.n:,.0f}',f'{a[metric]:.5f}',f'{b[metric]:.5f}']):
        ax.text(x,5-i,txt,ha='right' if x else 'left',va='center',fontsize=8.3,
                color=teal if x>.9 else ink)
fig.text(.002,.95,'a',weight='bold',fontsize=11)
fig.text(.592,.95,'b',weight='bold',fontsize=11)


def forest(rect, entries, title, names=None, shading=False):
    a = fig.add_axes(rect)
    a.set_ylim(-.5, len(entries)-.5)
    a.axvline(0, color='#788B94', lw=.85, ls='--', zorder=1)
    a.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
    a.tick_params(axis='x', labelsize=7.6)
    for j, (ds, model, ref, met) in enumerate(entries):
        z = p.loc[(ds,model,ref,met)]
        y = len(entries)-1-j
        if shading and not j%2:
            a.axhspan(y-.5,y+.5,color='#F0F5F6',lw=0,zorder=0)
        col = teal if met==metric else orange
        a.plot([z.low*1000,z.high*1000],[y,y],lw=1.35,color=col,solid_capstyle='round')
        a.plot(z.delta*1000,y,'o' if met==metric else 's',ms=4.5,mec='white',mew=.5,color=col)
    a.margins(x=.065)
    if names:
        a.set_yticks(np.arange(len(names))[::-1],names,fontsize=8.2)
    else:
        a.set_yticks([])
    a.set_title(title,fontsize=8.7,pad=5,weight='bold')
    return a


forest([.638,.568,.344,.34],[(ds,'fusion','mag',metric) for ds in cases],
       'Change in cPCC (×1,000)',shading=True)
fig.text(.002,.426,'c',weight='bold',fontsize=11)
fig.text(.036,.426,'K562 → RPE1 on 1,628 shared targets',weight='bold',fontsize=9.6)
models = ['fusion','fusion_flat','duo','mag_bands','bands','bands_null']
titles = ['Wave blend','Flat blend','Two global gains','MagAOP bands','Joint bands','Permuted bands']
for left,met,title,names in [(.275,metric,'Change in cPCC (×1,000)',titles),
                             (.66,'pds','Change in PDS (×1,000)',None)]:
    forest([left,.076,.315,.275],[('rpe1_transfer',m,'mag',met) for m in models],title,names,True)
for ext in ['png','pdf','svg']:
    fig.savefig(out / ('Fig13.'+ext),dpi=470)


from itertools import combinations_with_replacement
from matplotlib.colors import LinearSegmentedColormap, Normalize

folds = pd.read_csv(base/'results/strict_folds.csv').pivot(
    index='fold', columns='method', values=metric)
weights = pd.read_csv(base/'results/strict_weights.csv').set_index('fold')
delta = folds.fusion - folds.mag
fig, axes = plt.subplots(1, 2, figsize=(7.12, 3.42))
fig.subplots_adjust(top=.84, bottom=.13, left=.04, right=.99, wspace=.16)
cmaps = [LinearSegmentedColormap.from_list('alpha', ['#F2F5F6','#55BAAF']),
         LinearSegmentedColormap.from_list('change', ['#EA956A','#F2F5F6','#55BAAF'])]
for j, (ax, title) in enumerate(zip(axes, ['Wave weight', 'Change in cPCC'])):
    ax.set_xlim(-.5,4.5)
    ax.set_ylim(4.5,-.5)
    ax.set_title(title,weight='bold',fontsize=9.5,pad=15)
    ax.set_xticks(range(5),list('ABCDE'))
    ax.xaxis.tick_top()
    ax.set_yticks(range(5),list('ABCDE'))
    ax.tick_params(length=0)
    ax.spines['bottom'].set_visible(False)
    norm = Normalize(0,.23) if j==0 else Normalize(-.12,.12)
    for i,(row,col) in enumerate(combinations_with_replacement(range(5), 2)):
        val = weights.weight_wave[i] if j==0 else delta[i]
        face = cmaps[j](norm(val))
        ax.add_patch(plt.Rectangle((col-.49,row-.49),.98,.98,fc=face,ec='white',lw=.6))
        label = f'{val:.3f}' if j==0 or val==0 else f'{val:+.4f}'.replace('-', '−')
        ax.text(col,row-.105,label,ha='center',va='center',fontsize=8.1,weight='bold' if val else 'normal')
        ax.text(col,row+.21, f'n = {weights.n_test[i]:.0f}',ha='center',va='center',fontsize=7.2,color=ink)
    ax.text(.02,.12,['8 of 15 splits\nuse MagAOP alone','3 higher, 4 lower\n8 unchanged'][j],
            transform=ax.transAxes,color=grey,fontsize=8.4,linespacing=1.4)
fig.text(.006,.937,'a',weight='bold',fontsize=11)
fig.text(.51,.937,'b',weight='bold',fontsize=11)
fig.text(.51,.039,'Held-out gene groups in the Norman screen',ha='center',fontsize=8.5)
for ext in ['png','pdf','svg']:
    fig.savefig(out / ('Fig14.'+ext),dpi=470)
