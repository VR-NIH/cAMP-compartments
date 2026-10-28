from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Arc

root=Path(__file__).resolve().parent
data=root/'data';out=root/'figures';out.mkdir(exist_ok=True)
p=np.genfromtxt(data/'stationary_profiles.csv',delimiter=',',names=True)
t=np.genfromtxt(data/'timecourses.csv',delimiter=',',names=True)
s=np.genfromtxt(data/'scaled_timecourses.csv',delimiter=',',names=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
    'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
    'axes.linewidth':.6,'lines.linewidth':1.1,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors=['#1767A6','#C76B15','#008574'];Ds=[100,300,700]
fig,axs=plt.subplots(3,2,figsize=(7,8.25))
fig.subplots_adjust(left=.11,right=.97,bottom=.065,top=.95,hspace=.61,wspace=.36)

def title(ax,label,text):
    ax.set_title(text,loc='left',pad=9,fontweight='medium')
    ax.text(-.20,1.08,label,transform=ax.transAxes,fontsize=11,fontweight='bold',va='bottom')
    ax.tick_params(width=.6,length=3)

ax=axs[0,0];title(ax,'A','A finite membrane source')
ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-1.5,1.6);ax.set_ylim(-1.32,1.48)
ax.add_patch(Circle((0,0),1,fill=False,lw=1.4,color='#354A5C'))
ax.add_patch(Arc((0,0),2,2,theta1=78,theta2=102,lw=5,color=colors[1]))
for x in [-.16,0,.16]:ax.annotate('',xy=(x,.65),xytext=(x,1.22),arrowprops=dict(arrowstyle='->',lw=.8,color=colors[1]))
ax.plot([0,0],[.94,-.5],':',color='#617386',lw=.8)
ax.annotate('Depth z',xy=(0,.35),xytext=(.28,.3),fontsize=8,arrowprops=dict(arrowstyle='->',lw=.7))
ax.text(0,-1.23,r'$R=10\ \mu$m',ha='center',fontsize=8)
ax.text(.66,1.02,'100 ACs\n50 cAMP/s per AC',ha='left',fontsize=7)
ax.text(-1.42,1.3,r'$a=0.5\ \mu$m',fontsize=8)
ax.annotate('',xy=(-.16,1.0),xytext=(-.65,1.24),arrowprops=dict(arrowstyle='-',lw=.7))
ax.text(0,-.65,'No removal\nNo buffering',fontsize=7,ha='center')

ax=axs[0,1];title(ax,'B','Accumulation and spatial excess')
q=t[t['D_um2_s']==100]
ax.semilogx(q['t_s'],q['total_nM'],color=colors[0],label=r'Local $C$ at 2 $\mu$m')
ax.semilogx(q['t_s'],q['mean_nM'],'--',color='#535B65',label=r'Cell mean $\langle C\rangle$')
ax.semilogx(q['t_s'],q['excess_nM'],color=colors[1],label=r'Excess $\Delta C$')
ax.set(xlim=(.0003,30),ylim=(0,70),xlabel='Time after source onset (s)',ylabel='cAMP (nM)')
ax.legend(loc='upper left',frameon=False,handlelength=2)
ax.text(.04,.42,r'$D=100\ \mu$m$^2$/s',transform=ax.transAxes,ha='left',fontsize=7)

ax=axs[1,0];title(ax,'C','Diffusivity changes amplitude')
for D,c in zip(Ds,colors):
    q=p[p['D_um2_s']==D];ax.plot(q['z_um'],q['excess_nM'],color=c,label=str(D))
ax.set(xlim=(0,4),ylim=(0,58),xlabel=r'Depth below source, $z$ ($\mu$m)',ylabel=r'Stationary excess, $\Delta C_\infty$ (nM)')
ax.legend(title=r'$D$ ($\mu$m$^2$/s)',frameon=False,loc='upper right',title_fontsize=7)

ax=axs[1,1];title(ax,'D','Spatial profiles collapse')
for i,(D,c) in enumerate(zip(Ds,colors)):
    q=p[p['D_um2_s']==D]
    if i==0:ax.plot(q['z_um'],q['normalized_excess'],color=c)
    else:
        ids=np.arange(5+i*4,len(q),14)
        ax.plot(q['z_um'][ids],q['normalized_excess'][ids],linestyle='none',marker=['','o','s'][i],ms=3.5,mfc='none',mec=c,mew=.75)
ax.set(xlim=(0,4),ylim=(0,1.05),xlabel=r'Depth below source, $z$ ($\mu$m)',ylabel=r'$\Delta C_\infty(z)\,/\,\Delta C_\infty(0)$')
ax.text(.97,.91,'100: line\n300: circles\n700: squares',transform=ax.transAxes,ha='right',va='top',fontsize=7)

ax=axs[2,0];title(ax,'E','Diffusivity changes timing')
for D,c in zip(Ds,colors):
    q=t[t['D_um2_s']==D];ax.semilogx(q['t_s'],q['excess_nM'],color=c)
ax.set(xlim=(.0003,3),ylim=(0,6.8),xlabel='Time after source onset (s)',ylabel=r'Excess at 2 $\mu$m (nM)')
ax.text(.03,.95,r'$D=100,\ 300,\ 700\ \mu$m$^2$/s',transform=ax.transAxes,va='top',fontsize=7)

ax=axs[2,1];title(ax,'F','Scaled transients collapse')
for i,(D,c) in enumerate(zip(Ds,colors)):
    q=s[s['D_um2_s']==D]
    if i==0:ax.semilogx(q['D_t_over_R2'],q['excess_over_stationary'],color=c)
    else:
        ids=np.arange(i*5,len(q),17)
        ax.semilogx(q['D_t_over_R2'][ids],q['excess_over_stationary'][ids],linestyle='none',marker=['','o','s'][i],ms=3.5,mfc='none',mec=c,mew=.75)
ax.set(xlim=(.001,3),ylim=(0,1.06),xlabel=r'Scaled time, $Dt/R^2$',ylabel=r'$\Delta C(2\ \mu\mathrm{m},t)\,/\,\Delta C_\infty(2\ \mu\mathrm{m})$')
ax.text(.97,.15,'Same symbols as D',transform=ax.transAxes,ha='right',fontsize=7)
for ext in ['png','pdf','svg','eps']:
    fig.savefig(out/f'Figure1_diffusivity_collapse.{ext}',dpi=350,facecolor='white')
plt.close(fig)
print(out/'Figure1_diffusivity_collapse.png')
