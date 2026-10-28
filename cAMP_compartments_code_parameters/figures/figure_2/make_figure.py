from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

root=Path(__file__).resolve().parent
assert json.loads((root/'data/removal_verification.json').read_text())['all_gates_pass']
p=np.genfromtxt(root/'data/stationary_profiles.csv',delimiter=',',names=True)
m=np.genfromtxt(root/'data/summary_metrics.csv',delimiter=',',names=True)
out=root/'figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
    'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
    'axes.linewidth':.6,'lines.linewidth':1.2,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors=['#354A5C','#1767A6','#C76B15','#008574']
das=[0,.1,1,10]
fig,axs=plt.subplots(2,2,figsize=(7,5.5))
fig.subplots_adjust(left=.11,right=.975,bottom=.10,top=.93,hspace=.53,wspace=.40)
def title(ax,label,text):
    ax.set_title(text,loc='left',pad=10)
    ax.text(-.20,1.09,label,transform=ax.transAxes,fontsize=11,fontweight='bold',va='bottom')
    ax.tick_params(width=.6,length=3)
ax=axs[0,0];title(ax,'A','Removal controls the cellular mean')
x=np.geomspace(.1,10,100)
ax.loglog(x,5000/(100*x/100*(4*np.pi*1000/3))*1.6605390671738467,'--',color=colors[0],label=r'$Q/(kV)$')
for row,c in zip(m[1:],colors[1:]):
    ax.plot(row['Da'],row['mean_nM'],'o',color=c,ms=5)
    ax.annotate(f"{row['mean_nM']:.3g}",(row['Da'],row['mean_nM']),xytext=(7,6),textcoords='offset points',fontsize=7)
ax.set(xlim=(.065,20),ylim=(.1,50),xticks=[.1,1,10],xlabel=r'Cellular Damköhler number, $Da_R$',ylabel='Steady cell-volume mean (nM)')
ax.xaxis.set_major_formatter(ScalarFormatter());ax.legend(frameon=False,loc='lower left')
ax=axs[0,1];title(ax,'B','Proximal excess persists')
for da,c in zip(das,colors):
    q=p[p['Da']==da]
    ax.plot(q['z_um'],q['excess_nM'],color=c,label='No removal' if da==0 else rf'$Da_R={da:g}$')
ax.set(xlim=(0,2),ylim=(0,58),xlabel=r'Depth below source, $z$ ($\mu$m)',ylabel=r'Stationary excess, $\Delta C$ (nM)')
ax.legend(frameon=False,loc='upper right')
ax=axs[1,0];title(ax,'C','Small changes in proximal shape')
for da,c in zip(das,colors):
    q=p[p['Da']==da]
    ax.plot(q['z_um'],q['normalized_excess'],color=c)
ax.set(xlim=(0,.75),ylim=(0,1.03),xlabel=r'Depth below source, $z$ ($\mu$m)',ylabel=r'$\Delta C(z)\,/\,\Delta C(0)$')
ax.axvline(.1,ls=':',color='#88939D',lw=.7)
ax.text(.97,.92,'Colors as in B',ha='right',transform=ax.transAxes,fontsize=7)
ax=axs[1,1];title(ax,'D','Removal increases spatial contrast')
xx=np.arange(4);rat=m['contrast_0p25_over_2']
ax.plot(xx,rat,color=colors[0],lw=.8)
for i,(r,c) in enumerate(zip(rat,colors)):
    ax.plot(i,r,'o',color=c,ms=5)
    ax.annotate(f'{r:.2f}',(i,r),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7)
ax.set(xlim=(-.35,3.4),ylim=(4.5,9),xticks=xx,xticklabels=['None','0.1','1','10'],
    xlabel=r'Removal condition, $Da_R$',ylabel=r'$\Delta C(0.25\ \mu\mathrm{m})\,/\,\Delta C(2\ \mu\mathrm{m})$')
for ext in ['png','pdf','svg','eps']:
    fig.savefig(out/f'Figure2_uniform_removal.{ext}',dpi=350,facecolor='white')
plt.close(fig)
print(out/'Figure2_uniform_removal.png')
