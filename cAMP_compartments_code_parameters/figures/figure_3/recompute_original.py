#!/usr/bin/env python3
"""Finite-site 3D buffer sweep; manuscript figure numbering is kept out of the artwork."""
from __future__ import annotations
import csv
import json
import os
import sys
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from finite_site_solver import run, setup

ROOT=Path(__file__).resolve().parent
KD=(100.,300.,1000.) # nM
SITES=(1.,3.,10.)  # uM
DT=.04; NR=80;NT=160; TEND=50.;PULSE=40.
REP=((100.,1.),(300.,3.),(1000.,10.),(100.,10.))
PROFILE_DEPTHS=np.unique(np.r_[np.geomspace(.02,8.,121),.02,2.])
COLORS={(100.,1.):'#377a9d',(300.,3.):'#8055a2',
        (1000.,10.):'#bf6b34',(100.,10.):'#a62f47'}


def save_csv(file,records):
    (ROOT/'results').mkdir(exist_ok=True)
    with (ROOT/'results'/file).open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)


def time_row(rows,t):
    return min(rows,key=lambda r:abs(r['t_s']-t))


def scalar(rows,field,t):
    r=time_row(rows,t)
    assert abs(r['t_s']-t)<1e-8
    return float(r[field])


def plot(by,baseline,summary,profiles):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,
      'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axs=plt.subplots(2,3,figsize=(18.,9.3),layout='constrained')
    fig.suptitle('Finite-site binding changes transient free cAMP and an equilibrium storage estimate',
                 weight='semibold',size=14)
    for ax,field,title,low in ((axs[0,0],'C20_nM','A  Free cAMP at 20 nm, 1 s',90),
                               (axs[0,1],'C2um_nM','B  Free cAMP at 2 µm, 1 s',20)):
        base=scalar(baseline,field,1.)
        matrix=np.array([[100*scalar(by[(kd,bt)],field,1.)/base for bt in SITES]
                         for kd in KD])
        im=ax.imshow(matrix,cmap='viridis',vmin=low,vmax=100,aspect='auto')
        for i in range(len(KD)):
            for j in range(len(SITES)):
                val=matrix[i,j]
                ax.text(j,i,f'{val:.1f}%',ha='center',va='center',
                        color='white' if val<low+.48*(100-low) else '#202d39',weight='semibold')
        ax.set(title=title,xlabel='Immobile site total (µM)',
               ylabel='Buffer Kd (nM)',xticks=range(len(SITES)),yticks=range(len(KD)),
               xticklabels=[str(int(bt)) for bt in SITES],
               yticklabels=[str(int(kd)) for kd in KD])
        fig.colorbar(im,ax=ax,label='Free concentration / no-buffer value (%)',shrink=.8)
    ax=axs[0,2]
    diffusivity={(m['kd_nM'],m['sites_uM']):m['bulk_equilibrium_Deff_um2_s']
                 for m in summary['metrics']}
    matrix=np.array([[diffusivity[(kd,bt)] for bt in SITES] for kd in KD])
    im=ax.imshow(matrix,cmap='viridis',norm=LogNorm(vmin=1.,vmax=100.),aspect='auto')
    for i in range(len(KD)):
        for j in range(len(SITES)):
            ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',
                    color='white' if matrix[i,j]<10 else '#202d39',weight='semibold')
    ax.set(title='C  Bulk equilibrium D-eff estimate',
           xlabel='Immobile site total (µM)',ylabel='Buffer Kd (nM)',
           xticks=range(len(SITES)),yticks=range(len(KD)),
           xticklabels=[str(int(bt)) for bt in SITES],
           yticklabels=[str(int(kd)) for kd in KD])
    fig.colorbar(im,ax=ax,label='D / mean equilibrium capacity (µm²/s)',shrink=.8)
    ax=axs[1,0]
    ax.plot([r['t_s'] for r in baseline],[r['C2um_nM'] for r in baseline],
            color='#273e53',lw=2.1,label='No buffer')
    ax.axhline(summary['shared_steady_C2um_nM'],color='#737d86',ls='--',lw=1,
               label='Shared stationary free level')
    for key in REP:
        r=by[key]
        ax.plot([x['t_s'] for x in r],[x['C2um_nM'] for x in r],
                lw=2,color=COLORS[key],label=f'{key[0]:g} nM / {key[1]:g} µM')
    ax.axvline(PULSE,color='#737d86',ls=':',lw=1)
    ax.set(title='D  Free cAMP at 2 µm: source on for 40 s',
           xlabel='Time (s)',ylabel='Free cAMP (nM)',xlim=(0,TEND))
    ax.legend(title='Kd / site total',fontsize=7.,title_fontsize=7.5,
              loc='center',bbox_to_anchor=(.48,.25))
    ax=axs[1,1]
    ax.axhline(0,color='#273e53',ls='--',lw=1.5)
    base={r['t_s']:r['near_far_nM'] for r in baseline}
    for key in REP:
        sub=[r for r in by[key] if .02<r['t_s']<=5.]
        ax.plot([r['t_s'] for r in sub],
                [100*(r['near_far_nM']/base[r['t_s']]-1) for r in sub],
                color=COLORS[key],lw=2,label=f'{key[0]:g} nM / {key[1]:g} µM')
    ax.set(title='E  Early near–far contrast relative to no buffer',
           xlabel='Time under stimulus (s)',
           ylabel='Change in C(20 nm) − C(2 µm) (%)',xlim=(0,5))
    ax=axs[1,2]
    zz=profiles['depth_um']
    ax.plot(zz,profiles['steady_nM'],color='#727d87',ls='--',lw=1.8,
            label='Shared stationary free profile')
    ax.plot(zz,profiles['no_buffer_1s_nM'],color='#273e53',lw=2,
            label='No buffer, 1 s')
    ax.plot(zz,profiles['strongest_1s_nM'],color=COLORS[(100.,10.)],lw=2,
            label='100 nM / 10 µM, 1 s')
    ax.set(title='F  Source-normal free-cAMP profiles',
           xlabel='Depth below source center (µm)',ylabel='Free cAMP (nM)',
           xscale='log',yscale='log',xlim=(.02,8.),ylim=(.01,300.))
    ax.legend(fontsize=7.6,loc='lower left')
    for ax in axs.flat:ax.grid(alpha=.16)
    (ROOT/'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures'/'Fig3_finite_site_buffers.png',dpi=195)
    fig.savefig(ROOT/'figures'/'Fig3_finite_site_buffers.svg')
    plt.close(fig)


def render_from_saved_results():
    """Regenerate the figure from saved numerical outputs without recomputing kinetics."""
    with (ROOT/'results'/'Figure3_finite_site_summary.json').open() as fp:
        summary=json.load(fp)
    with (ROOT/'results'/'Figure3_finite_site_transients.csv').open(newline='') as fp:
        data=[{key:float(value) for key,value in row.items()}
              for row in csv.DictReader(fp)]
    baseline=[row for row in data if row['sites_uM']==0.]
    by={(kd,bt):[row for row in data if row['kd_nM']==kd and row['sites_uM']==bt]
        for kd in KD for bt in SITES}
    with (ROOT/'results'/'Figure3_finite_site_axial_profiles.csv').open(newline='') as fp:
        rows=list(csv.DictReader(fp))
    profiles={key:np.asarray([float(row[key]) for row in rows]) for key in rows[0]}
    plot(by,baseline,summary,profiles)


def main():
    baseline,unmeta=run(300.,0.,nr=NR,nt=NT,dt=DT,stop=TEND,off=PULSE,
                       profile_depths_um=PROFILE_DEPTHS)
    by={};allrows=list(baseline); metrics=[]
    p=setup(NR,NT,DT,0.,300.)
    exact20,exact2=p['m'].axis_from_field(p['steady'].reshape(NR,NT),[.02,2.])
    steady_profile=p['m'].axis_from_field(p['steady'].reshape(NR,NT),PROFILE_DEPTHS)
    profiles=[dict(depth_um=z,steady_nM=s,no_buffer_1s_nM=u)
              for z,s,u in zip(PROFILE_DEPTHS,steady_profile,unmeta['profile_at_1s_nM'])]
    for kd in KD:
        for bt in SITES:
            rows,meta=run(kd,bt,nr=NR,nt=NT,dt=DT,stop=TEND,off=PULSE,
                          profile_depths_um=PROFILE_DEPTHS if (kd,bt)==(100.,10.) else None)
            by[(kd,bt)]=rows;allrows.extend(rows)
            if (kd,bt)==(100.,10.):
                for row,value in zip(profiles,meta['profile_at_1s_nM']):
                    row['strongest_1s_nM']=value
            capacity=1.+1000.*bt*kd/(kd+p['steady'])**2
            bulk_capacity=capacity@p['vol']/p['m'].volume
            metrics.append(dict(kd_nM=kd,sites_uM=bt,
                bulk_equilibrium_capacity=bulk_capacity,
                bulk_equilibrium_Deff_um2_s=100./bulk_capacity,
                source20_equilibrium_Deff_um2_s=100./(1.+1000.*bt*kd/(kd+exact20)**2),
                free20_1s_nM=scalar(rows,'C20_nM',1.),
                free2um_1s_nM=scalar(rows,'C2um_nM',1.),
                free20_40s_nM=scalar(rows,'C20_nM',40.),
                free2um_40s_nM=scalar(rows,'C2um_nM',40.),
                free2um_45s_nM=scalar(rows,'C2um_nM',45.),
                free20_1s_pct_unbuffered=100*scalar(rows,'C20_nM',1.)/scalar(baseline,'C20_nM',1.),
                free2um_1s_pct_unbuffered=100*scalar(rows,'C2um_nM',1.)/scalar(baseline,'C2um_nM',1.),
                contrast_1s_change_pct=100*(scalar(rows,'near_far_nM',1.)/
                                           scalar(baseline,'near_far_nM',1.)-1),
                max_newton_iterations=meta['max_newton_iterations']))
            print('Done:',kd,bt,'at1s',metrics[-1]['free20_1s_nM'],
                  metrics[-1]['free2um_1s_nM'],flush=True)
    save_csv('Figure3_finite_site_transients.csv',allrows)
    save_csv('Figure3_finite_site_metrics.csv',metrics)
    save_csv('Figure3_finite_site_axial_profiles.csv',profiles)
    summary=dict(model='Fully implicit conservative 3D finite-volume diffusion with saturable finite-site binding',
      parameters=dict(kd_nM=KD,sites_uM=SITES,koff_s_inv=1.,
        kon_nM_inv_s_inv='koff / Kd',D_um2_s=100.,R_um=10.,
        projected_source_radius_um=.268,Q_molecules_s=10000.,
        k_free_s_inv=1.,pulse_s=PULSE,mesh=[NR,NT],dt_s=DT),
      shared_steady_C20_nM=exact20,
      shared_steady_C2um_nM=exact2,
      unbuffered_equilibrium_Deff_um2_s=100.,
      initial_occupied_sites_nM=0.,metrics=metrics,
      effective_diffusivity_definition='Equilibrium storage proxy D / volume_mean[1 + Btot*Kd/(Kd+c_steady(x))^2]. Only applies to long-time rapid-equilibrium redistribution, not the simulated finite-rate transient or free-cAMP diffusion coefficient.',
      note='Same source/sink free steady field across all binding conditions; at t=40 some conditions are not at steady state.')
    plot(by,baseline,summary,{key:np.asarray([row[key] for row in profiles]) for key in profiles[0]})
    (ROOT/'results'/'Figure3_finite_site_summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1:]==['--render-only']:
        render_from_saved_results()
    elif len(sys.argv)==1:
        main()
    else:
        raise SystemExit('Usage: python build_fig3.py [--render-only]')
