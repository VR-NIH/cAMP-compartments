"""Rebuild all figure formats from the exported CSV data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
cases=pd.read_csv(ROOT/'data/source_cases.csv');refs=pd.read_csv(ROOT/'data/shape_references.csv');scaled=pd.read_csv(ROOT/'data/scaled_profiles.csv')
fig,axs=plt.subplots(2,2,figsize=(7.2,6.1));fig.subplots_adjust(left=.09,right=.975,bottom=.09,top=.89,wspace=.36,hspace=.45)
fig.suptitle('Active AC number and footprint determine local cAMP exposure',fontsize=11,y=.98)
blue='#2166AC';red='#B34A30'
ax=axs[0,0];ax.set_title('Two ways to enlarge the active footprint',loc='left',pad=10);ax.set_xlim(0,10);ax.set_ylim(0,7);ax.set_aspect('equal');ax.axis('off')
# All circles share the same data-coordinate radius scale.
ax.text(0,6.7,'Fixed active-AC density',color=blue,weight='bold')
for x,(_,r) in zip(np.linspace(.8,9.2,5),cases[cases.protocol=='fixed_density'].iterrows()):
    ax.add_patch(Circle((x,5.25),.78*r.a_nm/240,facecolor='#D6E6F4',edgecolor=blue))
    ax.text(x,4.25,f'{r.AC_count:.0f} ACs\n{r.a_nm:.1f} nm',ha='center',va='top',fontsize=6.8)
ax.text(0,3.05,'Fixed total output (100 active ACs)',color=red,weight='bold')
for x,(_,r) in zip(np.linspace(.8,9.2,5),cases[cases.protocol=='fixed_output'].iterrows()):
    ax.add_patch(Circle((x,1.7),.78*r.a_nm/240,facecolor='#F4DDD6',edgecolor=red))
    ax.text(x,.7,f'{r.a_nm:.0f} nm',ha='center',va='top',fontsize=7)
ax.text(0,-.15,'Disk radii labelled; all disks use the same scale.',fontsize=6.5)
ax=axs[0,1];colors=plt.cm.viridis(np.linspace(.02,.92,refs.a_nm.nunique()))
for (a,g),col in zip(refs.groupby('a_nm'),colors):ax.plot(g.z_nm,g.normalized_at_2nm,color=col,label=f'{a:.1f} nm' if a%1 else f'{a:g} nm')
g=refs[refs.a_nm==120];ax.plot(g.z_nm,g.point_normalized,'k--',lw=1,label='Point')
ax.set(xscale='log',xlim=(2,1800),ylim=(0,1.03),xlabel='Depth below membrane, z (nm)',ylabel='Source contribution / value at 2 nm')
ax.set_title('Larger disks broaden normalized profiles',loc='left',pad=10);ax.legend(frameon=True,facecolor='white',edgecolor='white',framealpha=1,title='Disk radius',loc='upper right',ncol=2,columnspacing=.8,handlelength=1.3,title_fontsize=7,fontsize=6.2)
ax=axs[1,0]
for proto,col,mark,label in [('fixed_density',blue,'o','Fixed density'),('fixed_output',red,'s','Fixed output')]:
    g=cases[cases.protocol==proto];ax.plot(g.a_nm,g.C20_nM,marker=mark,color=col,label=label,lw=1.8,ms=4)
ax.set(xlim=(15,252),ylim=(0,305),xlabel='Disk radius, a (nm)',ylabel='cAMP at 20 nm depth (nM)');ax.set_title('Absolute exposure depends on production',loc='left',pad=10);ax.legend(frameon=False,loc='lower right')
ax=axs[1,1]
for idx,((proto,n,a),g) in enumerate(scaled.groupby(['protocol','AC_count','a_nm'])):
    ax.plot(g.z_over_a,g.normalized_at_surface,color=blue if proto=='fixed_density' else red,ls='-' if proto=='fixed_density' else '--',lw=1.1)
ax.plot([.75,.75],[0,.5],':',color='.4');ax.plot([0,.75],[.5,.5],':',color='.4');ax.plot(.75,.5,'ko',ms=3)
ax.text(1,.53,'Half-surface depth = 0.75a',fontsize=7)
ax.text(1.3,.82,r'$u(z)/u(0)=\sqrt{1+(z/a)^2}-z/a$',fontsize=9)
ax.text(1.5,.69,'All ten source cases overlap',fontsize=7)
ax.set(xlim=(0,5),ylim=(0,1.03),xlabel='Scaled depth, z/a',ylabel='Source contribution / surface value');ax.set_title('Radius sets the axial shape scale',loc='left',pad=10)
for label,ax in zip('ABCD',axs.flat):
    ax.text(-.16,1.06,label,transform=ax.transAxes,weight='bold',fontsize=12)
    if ax.axison:
        ax.spines[['top','right']].set_visible(False);ax.tick_params(direction='out',length=3)
(ROOT/'figures').mkdir(exist_ok=True)
for ext in ['png','pdf','svg','eps']:fig.savefig(ROOT/f'figures/Figure5_AC_number_and_footprint.{ext}',dpi=400,facecolor='white')
