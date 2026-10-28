"""Independently solve the same closed-cell problem at each diffusivity."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import csv,json,time,platform
import numpy as np
import scipy
from scipy.optimize import brentq
from src.fv_sphere import Config,SphereFV
from src.references import sphere_axis_steady,disk_halfspace,MOLECULES_UM3_TO_NM as conv

root=Path(__file__).resolve().parent
out=root/'data';out.mkdir(exist_ok=True)
start=time.time()
z=np.unique(np.r_[np.linspace(0,4,121),.05,.1,.25,.375,.5,1,2,4])
times=np.geomspace(.0001,30,241)
tau=np.geomspace(.001,30,201)
diffs=[100.,300.,700.]
profiles=[];transients=[];scaled=[];metrics=[];check=[]
base_profile=base_scaled=None
for D in diffs:
    cfg=Config(D=D,Nr=180,Nt=360)
    model=SphereFV(cfg)
    p=model.sample_axis(z,excess=True)[:,0]*conv
    q=model.sample_axis([2.],times=times,excess=True)[0]*conv
    eq=float(model.sample_axis([2.],excess=True)[0,0]*conv)
    tq=tau*cfg.R**2/D
    sq=model.sample_axis([2.],times=tq,excess=True)[0]*conv/eq
    ref=sphere_axis_steady(z,D=D)*conv
    h=brentq(lambda t:float(model.sample_axis([2.],times=[t],excess=True)[0,0]*conv-eq/2),1e-5,5)
    if base_profile is None:base_profile=p.copy();base_scaled=sq.copy()
    masserr=np.max(np.abs(model.mean(times)/(cfg.Q*times/model.volume)-1))
    pscale=np.max(np.abs(p*D/100-base_profile))/np.max(np.abs(base_profile))
    sdiff=np.max(np.abs(sq-base_scaled))
    check.append(dict(D_um2_s=D,source_relative_error=abs(model.source.sum()/cfg.Q-1),
        mean_max_relative_error=float(masserr),stationary_scaling_max_peak_relative_error=float(pscale),
        normalized_transient_collapse_max_absolute_error=float(sdiff),
        sphere_series_max_relative_error=float(np.max(abs(p/ref-1)))))
    for zz,pp,rr in zip(z,p,ref):profiles.append([D,zz,pp,pp/p[0],rr,float(disk_halfspace(zz,D=D)*conv)])
    for t,v,m in zip(times,q,model.mean(times)*conv):transients.append([D,2.,t,v+m,m,v,eq])
    for t,x,v in zip(tq,tau,sq):scaled.append([D,2.,t,x,v])
    metric=dict(D_um2_s=D,source_surface_excess_nM=float(p[0]),excess_at_0p5_um_nM=float(p[z==.5][0]),
        excess_at_2_um_nM=eq,excess_at_4_um_nM=float(p[z==4][0]),t_half_at_2_um_s=float(h))
    if D==100:
        metric['mean_at_30_s_nM']=float(model.mean([30])[0]*conv)
        metric['total_at_30_s_nM']=dict(zip(['0.5','2','4'],(model.sample_axis([.5,2,4],times=[30])[:,0]*conv).tolist()))
        metric['stationary_difference_3_vs_30_s_nM']=float(np.max(abs(np.diff(model.sample_axis([.5,2,4],times=[3,30],excess=True)*conv,axis=1))))
    metrics.append(metric)
    print('Completed D',D,flush=True)
    del model

def write(name,header,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
write('stationary_profiles.csv',['D_um2_s','z_um','excess_nM','normalized_excess','sphere_series_excess_nM','planar_disk_contribution_nM'],profiles)
write('timecourses.csv',['D_um2_s','z_um','t_s','total_nM','mean_nM','excess_nM','stationary_excess_nM'],transients)
write('scaled_timecourses.csv',['D_um2_s','z_um','t_s','D_t_over_R2','excess_over_stationary'],scaled)
gates=dict(source=all(x['source_relative_error']<1e-12 for x in check),
 mean=all(x['mean_max_relative_error']<1e-8 for x in check),
 stationary_scaling=all(x['stationary_scaling_max_peak_relative_error']<1e-7 for x in check),
 transient_collapse=all(x['normalized_transient_collapse_max_absolute_error']<1e-7 for x in check),
 analytical_sphere_reference=all(x['sphere_series_max_relative_error']<.005 for x in check))
report=dict(configuration=dict(R_um=10,a_um=.5,Q_molecules_s=5000,D_um2_s=diffs,Nr=180,Nt=360,
    AC_count=100,turnover_per_AC_s=50,k_s=0,buffer_total=0),
    metrics=metrics,verification=check,gates=gates,all_gates_pass=all(gates.values()),
    scaling='At fixed Q and geometry: deltaC_D(z,t)=(D0/D)*deltaC_D0(z,t*D/D0). Stationary profiles scale as 1/D.',
    notes=['All three D values solved independently; curves are not copies rescaled from D=100.',
           'Normalized transient collapse at fixed z/R and a/R; time axis is Dt/R^2.',
           'Mean-subtracted stationary excess exists; total concentration has no steady state.',
           'Reference comparisons are independent spherical-cap series; planar disk is a local reference only.'],
    environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
    elapsed_s=time.time()-start)
(out/'diffusivity_verification.json').write_text(json.dumps(report,indent=2))
assert all(gates.values()),gates
print(json.dumps(report,indent=2))
