"""Two finite-disk source protocols and independent integral checks."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data'
D=100.;RATE=50.;NM=1e24/6.02214076e23
COUNTS=[10,20,40,80,100];RADII_FIXED_OUTPUT=[80.,120.,160.,200.,240.]
def axial(count,a_nm,z_nm):
    a=np.asarray(a_nm)*.001;z=np.asarray(z_nm)*.001
    return np.asarray(count)*RATE*NM/(np.pi*D*(np.hypot(a,z)+z))
def save(name,rows):
    with (DATA/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    DATA.mkdir(exist_ok=True)
    cases=[];profiles=[];scaled=[];qerrors=[];shape_errors=[];half_errors=[]
    z=np.unique(np.r_[np.geomspace(2,1800,360),20])
    protocols=[('fixed_density',n,30*np.sqrt(n/10)) for n in COUNTS]+[('fixed_output',100,a) for a in RADII_FIXED_OUTPUT]
    for protocol,n,a in protocols:
        q=n*RATE;c0=float(axial(n,a,0));c2=float(axial(n,a,2))
        half=brentq(lambda zz:float(axial(n,a,zz)/c0)-.5,0,10*a)
        cases.append(dict(protocol=protocol,AC_count=n,a_nm=a,Q_molecules_s=q,
            AC_density_um2=n/(np.pi*(a*.001)**2),surface_nM=c0,C20_nM=float(axial(n,a,20)),
            half_surface_depth_nm=half,fixed_radius30_output_control_C20_nM=float(axial(n,30,20))))
        for zi in z:
            u=float(axial(n,a,zi));profiles.append(dict(protocol=protocol,AC_count=n,a_nm=a,z_nm=zi,
                u_nM=u,normalized_at_2nm=u/c2,normalized_at_surface=u/c0))
        for x in np.linspace(0,5,101):
            y=float(axial(n,a,x*a)/c0);ref=1/(np.hypot(1,x)+x)
            scaled.append(dict(protocol=protocol,AC_count=n,a_nm=a,z_over_a=x,normalized_at_surface=y))
            shape_errors.append(abs(y-ref))
        half_errors.append(abs(half/(.75*a)-1))
        au=a*.001
        for zi in [0.,2.,20.,a,10*a]:
            zu=zi*.001
            integration=q*NM/(np.pi*au*au*D)*quad(lambda rho:rho/np.hypot(rho,zu),0,au,epsabs=1e-13,epsrel=1e-12)[0]
            qerrors.append(abs(integration/float(axial(n,a,zi))-1))
    # Panel B includes every radius tested in either protocol.
    refs=[]
    for a in sorted(set(c['a_nm'] for c in cases)):
        for zi in z:refs.append(dict(a_nm=a,z_nm=zi,normalized_at_2nm=float(axial(100,a,zi)/axial(100,a,2)),point_normalized=2/zi))
    save('source_cases.csv',cases);save('axial_profiles.csv',profiles);save('scaled_profiles.csv',scaled);save('shape_references.csv',refs)
    first=[c for c in cases if c['protocol']=='fixed_density'];second=[c for c in cases if c['protocol']=='fixed_output']
    gates=dict(disk_integral=max(qerrors)<1e-10,shape_collapse=max(shape_errors)<1e-12,
        half_depth=max(half_errors)<1e-10,
        fixed_density=bool(np.ptp([c['AC_density_um2'] for c in first])<1e-9),
        fixed_output=len(set(c['Q_molecules_s'] for c in second))==1,
        opposing_amplitude_trends=bool(np.all(np.diff([c['C20_nM'] for c in first])>0) and np.all(np.diff([c['C20_nM'] for c in second])<0)))
    gates={key:bool(value) for key,value in gates.items()}
    report=dict(all_gates_pass=all(gates.values()),gates=gates,quadrature_max_relative_error=max(qerrors),
        scaled_shape_max_absolute_error=max(shape_errors),half_depth_max_relative_error=max(half_errors),
        fixed_density_100_over_10_C20=first[-1]['C20_nM']/first[0]['C20_nM'],
        fixed_output_80_over_240_C20=second[0]['C20_nM']/second[-1]['C20_nM'],
        protocol_note='Fixed-output series revised to 100 ACs over 80/120/160/200/240 nm radii; all values recomputed from the exact axial formula.')
    (DATA/'verification.json').write_text(json.dumps(report,indent=2))
    (DATA/'parameters.json').write_text(json.dumps(dict(D_um2_s=D,rate_per_AC_s=RATE,fixed_density_AC_counts=COUNTS,
        fixed_density_reference_count=10,fixed_density_reference_radius_nm=30,
        fixed_output_AC_count=100,fixed_output_radii_nm=RADII_FIXED_OUTPUT,
        probe_depth_nm=20,normalization_depth_nm=2,removal_s_inverse=0,background_nM=0,
        geometry='Planar reflecting membrane, uniform disk source, unbounded three-dimensional half-space'),indent=2))
    print(json.dumps(dict(cases=cases,verification=report),indent=2));assert report['all_gates_pass']
if __name__=='__main__':main()
