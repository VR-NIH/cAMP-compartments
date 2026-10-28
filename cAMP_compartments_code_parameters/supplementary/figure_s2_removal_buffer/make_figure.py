"""Three steady-state response-contour panels on identical spatial scales."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
df=pd.read_csv(ROOT/'data/contours.csv')
colors={50:'#DDA21A',100:'#00A8CC',150:'#66BD63'}
fig,axes=plt.subplots(1,3,figsize=(7.6,3.3),sharex=True,sharey=True)
fig.subplots_adjust(left=.075,right=.98,top=.79,bottom=.30,wspace=.20)
fig.suptitle('Uniform removal shifts distal response contours',fontsize=11,y=.97)
fig.text(.5,.88,'Steady 20% activation; identical spatial scales',ha='center',fontsize=8)
conditions=[('no_removal','No removal'),('PDE','Uniform removal'),('PDE_buffer','Uniform removal + buffer')]
for letter,ax,(cond,title) in zip('ABC',axes,conditions):
    for label,ls in [('compact','-'),('wide','--')]:
        for k,col in colors.items():
            g=df[(df.condition==cond)&(df.disk==label)&(df.Khalf_nM==k)]
            for sign in [-1,1]:ax.plot(sign*g.radius_nm*.001,g.depth_nm*.001,color=col,ls=ls,lw=1.4)
    ax.axhline(0,color='.4',lw=.7);ax.set(xlim=(-2.3,2.3),ylim=(2.2,0),xlabel='Lateral position (µm)')
    ax.set_aspect('equal');ax.set_xticks([-2,0,2]);ax.set_yticks([0,1,2]);ax.spines[['top','right']].set_visible(False)
    ax.set_title(title,loc='center',fontsize=8,pad=8)
    ax.text(-.08,1.12,letter,transform=ax.transAxes,weight='bold',fontsize=11)
    ax.tick_params(labelsize=7,length=3)
axes[0].set_ylabel('Depth (µm)')
axes[2].text(.5,.10,'Same free-cAMP contours as B',transform=axes[2].transAxes,ha='center',fontsize=6.3,color='.35')
handles=[Line2D([0],[0],color=col,lw=2,label=f'{k} nM') for k,col in colors.items()]
handles += [Line2D([0],[0],color='#263346',lw=1.5,ls=ls,label=label) for label,ls in [('Compact','-'),('Wide','--')]]
fig.legend(handles=handles,ncol=5,loc='lower center',bbox_to_anchor=(.5,.025),frameon=False,fontsize=7,title='Half-activation concentration and source footprint',title_fontsize=7)
fig.text(.5,.215,r'Removal: $k=10$ s$^{-1}$, $\lambda=3.16$ µm    Buffer: 10 µM, $K_d=100$ nM, $k_{off}=1$ s$^{-1}$',ha='center',fontsize=7)
(ROOT/'figures').mkdir(exist_ok=True)
for ext in ['png','pdf','svg','eps']:fig.savefig(ROOT/f'figures/Supplement_uniform_removal_buffer.{ext}',dpi=400,facecolor='white')
