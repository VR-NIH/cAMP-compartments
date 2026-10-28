from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent;data=root/'data';out=root/'figures';out.mkdir(exist_ok=True)
assert json.loads((data/'revision_verification.json').read_text())['all_gates_pass']
a=np.genfromtxt(data/'analytical_profiles.csv',delimiter=',',names=True)
f=np.genfromtxt(data/'finite_cell_profiles.csv',delimiter=',',names=True)
m=np.genfromtxt(data/'comparison_metrics.csv',delimiter=',',names=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,
    'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.5,
    'axes.linewidth':.6,'lines.linewidth':1.2,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors={25:'#1767A6',50:'#C76B15',100:'#008574'};ink='#354A5C'
fig,axs=plt.subplots(2,2,figsize=(7,5.5))
fig.subplots_adjust(left=.12,right=.975,bottom=.11,top=.93,hspace=.53,wspace=.40)
def title(ax,letter,text):
    ax.set_title(text,loc='left',pad=10)
    ax.text(-.23,1.1,letter,transform=ax.transAxes,fontsize=11,fontweight='bold',va='bottom')
    ax.tick_params(width=.6,length=3)
ax=axs[0,0];title(ax,'A','Finite area limits proximal amplitude')
for rad,col in colors.items():
    q=a[a['a_nm']==rad]
    ax.loglog(q['z_nm'],q['disk_nM'],color=col,label=f'Disk, {rad} nm')
q=a[a['a_nm']==50]
ax.loglog(q['z_nm'],q['point_equal_Q_nM'],'--',color=ink,label='Point, same Q')
ax.set(xlim=(2,1000),ylim=(.7,1100),xlabel=r'Depth below source, $z$ (nm)',ylabel='Planar source contribution (nM)')
ax.legend(frameon=False,loc='upper right',handlelength=1.6)
ax.text(.03,.04,r'$Q=500$ molecules/s',transform=ax.transAxes,fontsize=7)
ax=axs[0,1];title(ax,'B','Finite cells retain the disk profile')
ax.plot(q['z_nm'],q['disk_normalized'],'--',color=colors[50],label='Planar disk')
ax.plot(q['z_nm'],q['point_anchor_normalized'],':',color=ink,label='Matched point')
for da,col in [(0,colors[25]),(10,colors[100])]:
    r=f[(f['a_nm']==50)&(f['Da_R']==da)]
    ax.plot(r['z_nm'],r['normalized_excess'],color=col,label='Cell, no removal' if da==0 else r'Cell, $Da_R=10$')
ax.set(xlim=(2,152),ylim=(0,1.03),xlabel=r'Depth below source, $z$ (nm)',ylabel='Profile / value at 2 nm')
ax.legend(frameon=False,loc='upper right',handlelength=1.6)
ax.text(.97,.34,r'$a=50$ nm',transform=ax.transAxes,ha='right',fontsize=7)
ax=axs[1,0];title(ax,'C','Removal matters farther from source')
base=f[(f['a_nm']==50)&(f['Da_R']==0)]
ax.axvspan(2,122,facecolor='#EDF4F8',lw=0)
for da,col in [(1,colors[50]),(10,colors[100])]:
    r=f[(f['a_nm']==50)&(f['Da_R']==da)]
    assert np.array_equal(base['z_nm'],r['z_nm'])
    ax.plot(r['z_nm'],100*(r['normalized_excess']/base['normalized_excess']-1),color=col,label=rf'$Da_R={da}$')
ax.axhline(0,color=ink,ls='--',lw=.7)
ax.set(xlim=(2,1000),ylim=(-25,1),xlabel=r'Depth below source, $z$ (nm)',ylabel='Normalized shape change (%)')
ax.legend(frameon=False,loc='lower left')
ax.text(.97,.92,r'$a=50$ nm',transform=ax.transAxes,ha='right',fontsize=7)
ax=axs[1,1];title(ax,'D','Source radius sets proximal shape')
for rad,col in colors.items():
    for da,marker in [(0,'o'),(10,'s')]:
        r=m[(m['a_nm']==rad)&(m['Da_R']==da)&np.isin(m['z_nm'],[32,62,122])]
        ax.plot(r['z_nm'],r['normalized_excess'],color=col,marker=marker,
            mfc='white' if da==0 else col,mew=.8,ms=5.2 if da==0 else 3.5,label=f'{rad} nm' if da==0 else None)
ax.set(xlim=(24,130),ylim=(.05,.85),xticks=[32,62,122],xlabel=r'Depth below source, $z$ (nm)',ylabel=r'Cell excess, $\Delta C(z)/\Delta C(2\,\mathrm{nm})$')
ax.legend(frameon=False,loc='upper right',title='Source radius',title_fontsize=6.5)
ax.text(.03,.06,r'○ no removal; ■ $Da_R=10$',transform=ax.transAxes,fontsize=6.5)
for ext in ['png','pdf','svg','eps']:fig.savefig(out/f'Figure4_finite_source_geometry.{ext}',dpi=350,facecolor='white')
plt.close(fig)
print(out/'Figure4_finite_source_geometry.png')
