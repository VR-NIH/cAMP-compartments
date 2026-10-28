"""Recompute all Fig. 2 observations and verify against a spherical series."""
from pathlib import Path
import csv, json
from dataclasses import asdict
import numpy as np
from src.fv_sphere import Config, SphereFV
from src.references import sphere_axis_steady, MOLECULES_UM3_TO_NM as NM

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'; OUT.mkdir(exist_ok=True)
cfg=Config(Nr=180,Nt=360)
model=SphereFV(cfg)
z=np.unique(np.r_[np.linspace(0,4,401),.025,.05,.1,.25,.375,.5,1,2,4])
profiles=[]; metrics=[]; checks=[]; scales=[]
baseline=None
for da in [0.,.1,1.,10.]:
    k=da*cfg.D/cfg.R**2
    mean=float(model.mean(k=k)[0])*NM if k else 0.
    excess=model.sample_axis(z,k=k,excess=True)[:,0]*NM
    norm=excess/excess[0]
    if da==0: baseline=norm.copy()
    analytic=sphere_axis_steady(z,Da=da,lmax=24000)*NM-mean
    error=float(np.max(np.abs(excess-analytic)/np.abs(analytic)))
    expected=cfg.Q/(k*model.volume)*NM if k else 0.
    mean_error=abs(mean-expected)/expected if k else abs(float(model.mean()[0])*NM)
    checks.append(dict(Da=da,max_relative_excess_error_vs_series=error,mean_balance_error=mean_error))
    def at(value,arr): return float(arr[np.flatnonzero(np.isclose(z,value))[0]])
    metrics.append(dict(Da=da,k_s_inverse=k,lambda_um=np.sqrt(cfg.D/k) if k else None,
        mean_nM=mean if k else None,surface_excess_nM=excess[0],surface_total_nM=excess[0]+mean if k else None,
        excess_0p25_nM=at(.25,excess),excess_2_nM=at(2,excess),
        contrast_0p25_over_2=at(.25,excess)/at(2,excess),
        normalized_shape_change_0p1_percent=100*(at(.1,norm)/at(.1,baseline)-1),
        normalized_shape_change_0p375_percent=100*(at(.375,norm)/at(.375,baseline)-1)))
    for zi,ci,ni,bi,ai in zip(z,excess,norm,baseline,analytic):
        profiles.append(dict(Da=da,k_s_inverse=k,z_um=zi,mean_nM=mean if k else '',
            total_nM=ci+mean if k else '',excess_nM=ci,normalized_excess=ni,
            shape_change_percent=100*(ni/bi-1),series_excess_nM=ai))
    if k:
        for L in [.1,.5,1.,10.]:
            scales.append(dict(Da_cell=da,k_s_inverse=k,L_um=L,Da_local=k*L*L/cfg.D,
                diffusion_time_s=L*L/cfg.D,removal_time_s=1/k,lambda_um=np.sqrt(cfg.D/k)))
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save('stationary_profiles.csv',profiles); save('summary_metrics.csv',metrics); save('length_scale_comparison.csv',scales)
gates=dict(source_balance=bool(abs(model.source.sum()/cfg.Q-1)<1e-12),
           mean_balance=all(x['mean_balance_error']<1e-8 for x in checks),
           independent_series=all(x['max_relative_excess_error_vs_series']<.001 for x in checks))
report=dict(configuration=asdict(cfg),checks=checks,gates=gates,all_gates_pass=all(gates.values()),
    note='Current stationary calculations rerun. Earlier mesh and transient tests are archived separately and were not rerun.')
(OUT/'removal_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(dict(metrics=metrics,verification=report),indent=2))
assert report['all_gates_pass']
