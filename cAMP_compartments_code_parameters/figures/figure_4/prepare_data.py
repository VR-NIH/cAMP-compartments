"""Prepare Fig. 4 data, check disk integration, and rerun the 50-nm sphere case."""
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.integrate import quad
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'source_data/small_cap'))
from src.fv_sphere import SphereFV,Config
from src.references import disk_halfspace,sphere_axis_steady,MOLECULES_UM3_TO_NM as NM
archive=root/'source_data/small_cap/results';out=root/'data';out.mkdir(exist_ok=True)
old=json.loads((archive/'verification_summary.json').read_text());assert old['status']=='PASS'
def read(name):
    with (archive/name).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
R,D,Q,z0=10.,100.,500.,.002
zs=np.unique(np.r_[np.geomspace(z0,2,500),.032,.062,.122,.152,1.])
analytical=[];metrics=[];quad_errors=[]
for a in [.025,.05,.1]:
    u=disk_halfspace(zs,D=D,Q=Q,a=a)*NM
    u0=float(disk_halfspace(z0,D=D,Q=Q,a=a))*NM
    for z,c in zip(zs,u):
        analytical.append(dict(a_nm=a*1000,z_nm=z*1000,disk_nM=c,point_equal_Q_nM=Q/(2*np.pi*D*z)*NM,
            disk_normalized=c/u0,point_anchor_normalized=z0/z))
    metrics.append(dict(a_nm=a*1000,surface_disk_nM=Q/(np.pi*D*a)*NM,disk_2nm_nM=u0,
        point_equal_Q_2nm_nM=Q/(2*np.pi*D*z0)*NM,
        point_over_disk_2nm=Q/(2*np.pi*D*z0)*NM/u0,
        point_Q_matching_disk_at_2nm_s_inverse=2*np.pi*D*z0*u0/NM,
        disk_half_surface_depth_nm=.75*a*1000))
    for z in [z0,.032,.062,1.]:
        numerical=Q/(np.pi*a*a*D)*quad(lambda rho:rho/np.hypot(rho,z),0,a,epsabs=1e-13,epsrel=1e-12)[0]
        quad_errors.append(abs(numerical/float(disk_halfspace(z,D=D,Q=Q,a=a))-1))
raw=read('finite_volume_profiles.csv');finest={25:320,50:270,100:270}
fv=[]
for r in raw:
    a=int(float(r['radius_nm']));nr=int(r['Nr'])
    if nr!=finest[a]:continue
    fv.append(dict(a_nm=a,Nr=nr,Nt=int(r['Nt']),Da_R=float(r['Da']),z_nm=float(r['z_nm']),
        excess_nM_at_archived_Q10000=float(r['excess_nM']),normalized_excess=float(r['normalized_at_2nm'])))
obs=[]
for a in [25,50,100]:
    def get(da,z):return next(r for r in fv if r['a_nm']==a and r['Da_R']==da and np.isclose(r['z_nm'],z))
    for z in [2,32,62,122,1000]:
        baseline=get(0,z)['normalized_excess']
        for da in [0,1,10]:
            r=get(da,z);obs.append(dict(a_nm=a,z_nm=z,Da_R=da,normalized_excess=r['normalized_excess'],
                shape_change_from_no_removal_percent=100*(r['normalized_excess']/baseline-1)))
save('analytical_profiles.csv',analytical);save('source_metrics.csv',metrics)
save('finite_cell_profiles.csv',fv);save('comparison_metrics.csv',obs)
# Current independent numerical check at the radius emphasized in panels B/C.
model=SphereFV(Config(R=R,a=.05,Q=10000,D=D,Nr=270,Nt=540))
checks=[]
zcheck=np.array([.002,.004,.008,.016,.032,.062,.122,.25,.5,1,2])
for da in [0,1,10]:
    mean=float(model.mean(k=da)[0]) if da else 0.
    new=model.sample_axis(zcheck,k=da,excess=True)[:,0]*NM
    reference=(sphere_axis_steady(zcheck,Da=da,R=R,a=.05,D=D,Q=10000,lmax=96000)-mean)*NM
    archived=np.array([next(r['excess_nM_at_archived_Q10000'] for r in fv if r['a_nm']==50 and r['Da_R']==da and np.isclose(r['z_nm'],z*1000)) for z in zcheck])
    checks.append(dict(Da_R=da,rerun_max_relative_difference=float(np.max(abs(new/archived-1))),
        series_max_relative_difference=float(np.max(abs(new/reference-1)))))
derived_errors=[]
for z_nm in [32,62,122,1000]:
    def norm_ref(da):
        rows=[r for r in raw if float(r['radius_nm'])==50 and int(r['Nr'])==270 and float(r['Da'])==da]
        values=[float(next(r['independent_spherical_series_excess_nM'] for r in rows if np.isclose(float(r['z_nm']),z))) for z in [2,z_nm]]
        return values[1]/values[0]
    for da in [1,10]:
        ref_change=100*(norm_ref(da)/norm_ref(0)-1)
        observed=next(r['shape_change_from_no_removal_percent'] for r in obs if r['a_nm']==50 and r['Da_R']==da and r['z_nm']==z_nm)
        derived_errors.append(abs(observed-ref_change))
gates=dict(archived_validation=all(old['passed'].values()),disk_quadrature=max(quad_errors)<1e-10,
    derived_removal_shape_agreement=max(derived_errors)<.01,
    current_50nm_rerun=all(c['rerun_max_relative_difference']<1e-8 for c in checks),
    current_50nm_series=all(c['series_max_relative_difference']<.005 for c in checks))
report=dict(all_gates_pass=all(gates.values()),gates=gates,current_50nm_checks=checks,
    analytical_Q_molecules_s=Q,archived_FV_Q_molecules_s=10000,
    archived_finest_reference_error=old['values']['fine_reference_max_relative_error'],
    disk_quadrature_max_relative_error=max(quad_errors),derived_shape_max_discrepancy_percentage_points=max(derived_errors),
    note='Current 50-nm case rerun; 25/100-nm profiles and all mesh refinements retained from the archived verified calculation. Analytical source contributions and finite-cell excesses remain distinct.')
(out/'revision_verification.json').write_text(json.dumps(report,indent=2))
(out/'parameters.json').write_text(json.dumps(dict(R_um=R,D_um2_s=D,source_radii_nm=[25,50,100],
    analytical_Q_molecules_s=Q,archived_FV_Q_molecules_s=10000,normalization_depth_nm=2,
    Da_R=[0,1,10],k_s_inverse=[0,1,10],lambda_um_at_k1=10,lambda_um_at_k10=np.sqrt(10),
    finest_mesh_by_radius_nm={'25':[320,640],'50':[270,540],'100':[270,540]},
    planar_far_background_nM=0,buffer_uM=0),indent=2))
print(json.dumps(dict(source_metrics=metrics,observations_50nm=[r for r in obs if r['a_nm']==50],verification=report),indent=2))
assert report['all_gates_pass']
