"""Build the revised six-panel figure from verified finite-rate simulations."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

root=Path(__file__).resolve().parent;data=root/'results';out=root/'figures';out.mkdir(exist_ok=True)
assert json.loads((data/'revision_verification.json').read_text())['all_gates_pass']
s=json.loads((data/'Figure3_finite_site_summary.json').read_text())
t=np.genfromtxt(data/'Figure3_finite_site_transients.csv',delimiter=',',names=True)
p=np.genfromtxt(data/'Figure3_finite_site_axial_profiles.csv',delimiter=',',names=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
    'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.5,
    'axes.linewidth':.6,'lines.linewidth':1.2,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(3,2,figsize=(7,8.25))
fig.subplots_adjust(left=.12,right=.975,bottom=.065,top=.95,hspace=.65,wspace=.40)
def title(ax,letter,text):
    ax.set_title(text,loc='left',pad=9)
    ax.text(-.23,1.09,letter,transform=ax.transAxes,fontsize=11,fontweight='bold',va='bottom')
    ax.tick_params(width=.6,length=3)
def heat(ax,mat,log=False):
    ax.imshow(mat,cmap='viridis',aspect='auto',**({'norm':LogNorm(1,100)} if log else {'vmin':0,'vmax':100}))
    for i in range(3):
        for j in range(3):
            val=mat[i,j]
            ax.text(j,i,f'{val:.1f}'+('' if log else '%'),ha='center',va='center',fontsize=8,
                    color='white' if val<(10 if log else 48) else '#172634')
    ax.set(xticks=range(3),yticks=range(3),xticklabels=['1','3','10'],yticklabels=['100','300','1000'],
        xlabel=r'Immobile site total, $B_T$ ($\mu$M)',ylabel=r'$K_d$ (nM)')
    ax.tick_params(length=0)
for ax,letter,key,heading in [(axs[0,0],'A','free20_1s_pct_unbuffered','Near source: free cAMP at 1 s'),
                              (axs[0,1],'B','free2um_1s_pct_unbuffered','Distal: free cAMP at 1 s')]:
    title(ax,letter,heading)
    heat(ax,np.array([m[key] for m in s['metrics']]).reshape(3,3))
    ax.text(.5,1.01,'20 nm' if letter=='A' else r'2 $\mu$m',transform=ax.transAxes,ha='center',fontsize=7)
base=t[t['sites_uM']==0]
colors={(1000,1):'#1767A6',(300,3):'#C76B15',(100,10):'#A62F47'}
ax=axs[1,0];title(ax,'C','Buffering delays rise and decay')
ax.axvspan(40,50,facecolor='#EEF1F4',lw=0)
ax.plot(base['t_s'],base['C2um_nM'],color='#354A5C',label='No buffer')
ax.axhline(s['shared_steady_C2um_nM'],ls='--',color='#7B858D',lw=.8)
for (kd,bt),col in colors.items():
    r=t[(t['kd_nM']==kd)&(t['sites_uM']==bt)]
    ax.plot(r['t_s'],r['C2um_nM'],color=col,label=f'{kd:g} / {bt:g}')
ax.set(xlim=(0,50),ylim=(0,17),xlabel='Time after source onset (s)',ylabel=r'Free cAMP at 2 $\mu$m (nM)')
ax.legend(title=r'$K_d$ (nM) / $B_T$ ($\mu$M)',title_fontsize=6.5,loc='lower center',bbox_to_anchor=(.41,.01),frameon=False,ncol=2,columnspacing=.6,handlelength=1.4)
ax.text(45,16.2,'Off',ha='center',va='top',fontsize=6.5)
ax=axs[1,1];title(ax,'D','Shared stationary free profile')
ax.loglog(p['depth_um'],p['steady_nM'],'--',color='#7B858D',label='Stationary, all buffers')
ax.loglog(p['depth_um'],p['no_buffer_1s_nM'],color='#354A5C',label='No buffer, 1 s')
ax.loglog(p['depth_um'],p['strongest_1s_nM'],color='#A62F47',label='100 nM / 10 µM, 1 s')
ax.set(xlim=(.02,8),ylim=(.01,300),xlabel=r'Depth below source, $z$ ($\mu$m)',ylabel='Free cAMP (nM)')
ax.legend(frameon=False,loc='lower left',handlelength=1.7)
ax=axs[2,0];title(ax,'E','Near–far concentration difference')
ax.axhline(0,ls='--',color='#354A5C',lw=.8)
for (kd,bt),col in colors.items():
    r=t[(t['kd_nM']==kd)&(t['sites_uM']==bt)]
    keep=(r['t_s']>0)&(r['t_s']<=5)
    vals=100*(r['near_far_nM'][keep]/base['near_far_nM'][keep]-1)
    ax.plot(r['t_s'][keep],vals,color=col)
ax.set(xlim=(0,5),xlabel='Time after source onset (s)',ylabel='Change from no buffer (%)')
ax.text(.97,.05,r'Difference: $C(20\,\mathrm{nm})-C(2\,\mu\mathrm{m})$',transform=ax.transAxes,ha='right',fontsize=6.5)
ax=axs[2,1];title(ax,'F','Equilibrium storage proxy')
heat(ax,np.array([m['bulk_equilibrium_Deff_um2_s'] for m in s['metrics']]).reshape(3,3),log=True)
ax.text(.5,1.01,r'$D/\langle\beta\rangle$ ($\mu$m$^2$/s)',transform=ax.transAxes,ha='center',fontsize=7)
for ext in ['png','pdf','svg','eps']:fig.savefig(out/f'Figure3_immobile_buffering.{ext}',dpi=350,facecolor='white')
plt.close(fig)
print(out/'Figure3_immobile_buffering.png')
