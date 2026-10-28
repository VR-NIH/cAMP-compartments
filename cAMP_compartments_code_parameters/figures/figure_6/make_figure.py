"""Rebuild the publication figure from calculated fields and contours."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
fields=np.load(ROOT/'data/concentration_fields.npz');contours=pd.read_csv(ROOT/'data/contours.csv');profiles=pd.read_csv(ROOT/'data/axial_response.csv');table=pd.read_csv(ROOT/'data/functional_domains.csv')
colors={50:'#DDA21A',100:'#00A8CC',150:'#66BD63'}
rx=fields['radius_nm'];zz=fields['depth_nm'];fullx=np.r_[-rx[:0:-1],rx]
fig,axes=plt.subplots(2,2,figsize=(7.4,5.3));fig.subplots_adjust(left=.10,right=.89,bottom=.18,top=.89,hspace=.51,wspace=.37)
fig.suptitle('Source geometry and effector sensitivity define response regions',fontsize=10.5,y=.97)
for ax,label in zip(axes[0],['compact','wide']):
    a=table[table.disk==label].iloc[0].disk_radius_nm;arr=fields[label]
    im=ax.pcolormesh(fullx,zz,np.c_[arr[:,1:][:,::-1],arr],shading='nearest',cmap='magma',vmin=0,vmax=400,rasterized=True)
    for k,col in colors.items():
        g=contours[(contours.disk==label)&(contours.half_response_nM==k)&(contours.response_fraction==.5)]
        for sign in [-1,1]:ax.plot(sign*g.radius_nm,g.depth_nm,color=col,lw=1.25)
    ax.plot([-a,a],[0,0],lw=3,color='white',solid_capstyle='butt',clip_on=False)
    ax.axhline(20,color='white',lw=.5,ls=':')
    ax.set_title(f'{label.capitalize()} source, radius {a:.0f} nm',loc='left',pad=8)
    ax.set(xlim=(-630,630),ylim=(545,0),xlabel='Lateral position (nm)',ylabel='Depth (nm)');ax.set_aspect('equal')
cbax=fig.add_axes([.918,.61,.014,.23]);fig.colorbar(im,cax=cbax,label='Source-generated cAMP (nM)',ticks=[0,100,200,300,400])
for ax,fraction,limit,zlimit in [(axes[1,0],.5,630,545),(axes[1,1],.2,2300,2170)]:
    for label,ls in [('compact','-'),('wide','--')]:
        for k,col in colors.items():
            g=contours[(contours.disk==label)&(contours.half_response_nM==k)&(contours.response_fraction==fraction)]
            for sign in [-1,1]:ax.plot(sign*g.radius_nm,g.depth_nm,color=col,lw=1.25,ls=ls)
    ax.axhline(20,color='.5',ls=':',lw=.6)
    ax.set(xlim=(-limit,limit),ylim=(zlimit,0),xlabel='Lateral position (nm)',ylabel='Depth (nm)');ax.set_aspect('equal')
    ax.set_title('50% activation contours' if fraction==.5 else '20% activation, expanded scale',loc='left',pad=8)
for label,ax in zip('ABCD',axes.flat):
    ax.text(-.19,1.06,label,transform=ax.transAxes,fontsize=11,weight='bold');ax.tick_params(length=3,labelsize=7)
    ax.spines[['top','right']].set_visible(False)
handles=[Line2D([0],[0],color=col,lw=2,label=f'{k} nM') for k,col in colors.items()]
handles += [Line2D([0],[0],color='#263346',lw=1.5,ls=ls,label=label.capitalize()) for label,ls in [('compact','-'),('wide','--')]]
fig.legend(handles=handles,ncol=5,loc='lower center',bbox_to_anchor=(.5,.035),frameon=False,title='Half-activation concentration and source footprint',title_fontsize=7)
(ROOT/'figures').mkdir(exist_ok=True)
for ext in ['png','pdf','svg','eps']:fig.savefig(ROOT/f'figures/Figure6_functional_response_regions.{ext}',dpi=400,facecolor='white')
