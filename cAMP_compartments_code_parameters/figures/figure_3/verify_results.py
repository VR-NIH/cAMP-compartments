"""Check archived observations and independently rerun the strongest 1-s case."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.sparse import diags
from finite_site_solver import setup,run,D,KOFF

root=Path(__file__).resolve().parent;out=root/'results'
s=json.loads((out/'Figure3_finite_site_summary.json').read_text())
t=np.genfromtxt(out/'Figure3_finite_site_transients.csv',delimiter=',',names=True)
p=np.genfromtxt(out/'Figure3_finite_site_axial_profiles.csv',delimiter=',',names=True)
def row(kd,bt,time):
    return t[(t['kd_nM']==kd)&(t['sites_uM']==bt)&np.isclose(t['t_s'],time)][0]
base=row(300,0,1);strong=row(100,10,1)
metrics={'near_free_1s_no_buffer_nM':float(base['C20_nM']),
    'far_free_1s_no_buffer_nM':float(base['C2um_nM']),
    'near_free_1s_strong_nM':float(strong['C20_nM']),
    'far_free_1s_strong_nM':float(strong['C2um_nM']),
    'ratio_1s_no_buffer':float(base['C20_nM']/base['C2um_nM']),
    'ratio_1s_strong':float(strong['C20_nM']/strong['C2um_nM']),
    'difference_1s_no_buffer_nM':float(base['near_far_nM']),
    'difference_1s_strong_nM':float(strong['near_far_nM']),
    'far_free_45s_no_buffer_nM':float(row(300,0,45)['C2um_nM']),
    'far_free_45s_strong_nM':float(row(100,10,45)['C2um_nM'])}
problem=setup(80,160,.04,10,100)
c=problem['steady'];v=problem['vol']
new_ss=problem['m'].axis_from_field(c.reshape(80,160),[.02,2])
ss_error=float(np.max(abs(new_ss-np.array([s['shared_steady_C20_nM'],s['shared_steady_C2um_nM']]))))
binding_checks=[];kinetics=[]
for kd in [100.,300.,1000.]:
    for bt in [1.,3.,10.]:
        B=bt*1000;kon=KOFF/kd;b=B*c/(kd+c)
        forward=kon*c*(B-b);reverse=KOFF*b
        bind_error=float(np.max(abs(forward-reverse))/max(1,float(np.max(forward))))
        residual=problem['L']@c+v*(c+forward-reverse)-problem['source']
        relative_residual=float(np.max(abs(residual))/np.max(problem['source']))
        binding_checks.append(dict(Kd_nM=kd,BT_uM=bt,binding_relative_residual=bind_error,free_steady_relative_residual=relative_residual))
        capture=kon*B
        kinetics.append(dict(Kd_nM=kd,BT_uM=bt,kon_nM_inverse_s_inverse=kon,
            initial_capture_s_inverse=capture,capture_time_s=1/capture,
            initial_binding_Da_at_source_radius=capture*.268**2/D,
            initial_binding_Da_at_2um=capture*2**2/D,
            initial_capture_length_um=np.sqrt(D/capture),low_free_buffer_capacity=B/kd))
fresh,meta=run(100,10,nr=80,nt=160,dt=.04,stop=1,off=40,profile_depths_um=p['depth_um'])
r=fresh[-1]
rerun_error=max(abs(r[k]/strong[k]-1) for k in ['C20_nM','C2um_nM'])
profile_error=float(np.max(abs(meta['profile_at_1s_nM']-p['strongest_1s_nM'])))
gates=dict(strongest_1s_rerun=bool(rerun_error<1e-8),saved_profile_match=bool(profile_error<1e-7),
           steady_match=ss_error<1e-8,
           all_binding_equilibria=all(x['binding_relative_residual']<1e-12 for x in binding_checks),
           all_free_stationary_residuals=all(x['free_steady_relative_residual']<1e-8 for x in binding_checks),
           near_far_difference=bool(np.max(abs(t['near_far_nM']-(t['C20_nM']-t['C2um_nM'])))<1e-10))
report=dict(gates=gates,all_gates_pass=all(gates.values()),metrics=metrics,
            strongest_1s_rerun_relative_difference=rerun_error,profile_absolute_difference_nM=profile_error,
            steady_absolute_difference_nM=ss_error,binding_checks=binding_checks,
            note='Current check reruns strongest condition to 1 s and verifies the shared stationary equations for all nine buffers. Full sweep, mesh and step-size comparisons are archived data, not newly rerun.')
(out/'revision_verification.json').write_text(json.dumps(report,indent=2))
with (out/'binding_kinetic_scales.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(kinetics[0]));w.writeheader();w.writerows(kinetics)
print(json.dumps(report,indent=2))
assert report['all_gates_pass']
