"""Steady 20% activation regions with uniform free-cAMP removal.
Screened half-space Green function integrated in source-plane polar coordinates
centered on the observation projection. Reversible immobile buffer stores cAMP
but has zero net reaction at steady state and hence leaves free C unchanged.
"""
from pathlib import Path
import csv,json
import numpy as np
from scipy.integrate import quad,simpson
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data'
D=100.;Q=10000.;AC_COUNT=200;RATE=50.;NM=1e24/6.02214076e23
RADII={'compact':30*np.sqrt(20),'wide':60*np.sqrt(20)}
KHALF=[50.,100.,150.];P=.2;K_REMOVE=10.;BT=10000.;KD=100.;KOFF=1.;KON=KOFF/KD

def C(r,z,a,k):
    """Free concentration nM; spatial arguments nm and k in s^-1."""
    lam=1000*np.sqrt(D/k) if k>0 else None
    pref=Q*NM*1000/(2*np.pi*np.pi*D*a*a)
    def radial(lo,hi):
        h0=np.hypot(lo,z);h1=np.hypot(hi,z)
        return h1-h0 if lam is None else lam*np.exp(-h0/lam)*(-np.expm1(-(h1-h0)/lam))
    if r==0:return pref*2*np.pi*radial(0,a)
    if r<=a:
        def fn(theta):
            hi=-r*np.cos(theta)+np.sqrt(max(0,a*a-r*r*np.sin(theta)**2))
            return radial(0,hi)
        value=2*(quad(fn,0,np.pi/2,epsabs=1e-8,epsrel=1e-10)[0]+quad(fn,np.pi/2,np.pi,epsabs=1e-8,epsrel=1e-10)[0])
    else:
        ratio=a/r
        def fn(t):
            ct=np.cos(t);root=np.sqrt(1-(ratio*np.sin(t))**2)
            mid=r*root;span=a*ct;jac=ratio*ct/root
            return radial(mid-span,mid+span)*jac
        value=2*quad(fn,0,np.pi/2,epsabs=1e-8,epsrel=1e-10)[0]
    return pref*value

def radius_at(z,a,k,threshold):
    if C(0,z,a,k)<=threshold:return 0.
    upper=Q*NM*1000/(np.pi*D*threshold)
    return brentq(lambda r:C(r,z,a,k)-threshold,0,upper,xtol=1e-7)
def contour(a,k,threshold,n):
    zmax=brentq(lambda z:C(0,z,a,k)-threshold,0,10000,xtol=1e-8)
    theta=np.linspace(0,np.pi/2,n);zs=zmax*np.sin(theta)
    rs=np.array([radius_at(z,a,k,threshold) if i<n-1 else 0. for i,z in enumerate(zs)])
    volume=simpson(np.pi*rs**2*zmax*np.cos(theta),x=theta)*1e-9
    return zs,rs,volume,zmax

def save(name,rows):
    with (DATA/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    DATA.mkdir(exist_ok=True)
    contours=[];rows=[];profiles=[];volume_errors=[];root_residuals=[];independent_errors=[];binding_residuals=[]
    for label,a in RADII.items():
        for k in [0.,K_REMOVE]:
            # Independent ring-coordinate integration of screened 1/distance.
            pref=Q*NM*1000/(2*np.pi*np.pi*D*a*a);lam=1000*np.sqrt(D/k) if k else np.inf
            for r,z in [(0,20),(.5*a,20),(a,20),(2*a,80),(600,500)]:
                def outer(s):
                    def inner(t):
                        dist=np.sqrt(r*r+s*s-2*r*s*np.cos(t)+z*z)
                        return np.exp(-dist/lam)/dist
                    return s*quad(inner,0,2*np.pi,epsabs=1e-10,epsrel=1e-9)[0]
                check=pref*quad(outer,0,a,epsabs=1e-8,epsrel=1e-9)[0]
                independent_errors.append(abs(check/C(r,z,a,k)-1))
            condition='no_removal' if k==0 else 'PDE'
            for kh in KHALF:
                th=kh*P/(1-P);zs,rs,volume,zmax=contour(a,k,th,257)
                _,_,coarse,_=contour(a,k,th,129);volume_errors.append(abs(volume/coarse-1))
                r20=radius_at(20,a,k,th)
                rows.append(dict(condition=condition,disk=label,radius_nm=a,removal_s_inverse=k,response_fraction=P,Khalf_nM=kh,contour_cAMP_nM=th,surface_cAMP_nM=C(0,0,a,k),axis_C20_nM=C(0,20,a,k),width_at_20nm_nm=2*r20,area_at_20nm_um2=np.pi*(r20*.001)**2,max_depth_nm=zmax,volume_um3=volume))
                for z,r in zip(zs,rs):
                    contours.append(dict(condition=condition,disk=label,Khalf_nM=kh,depth_nm=z,radius_nm=r))
                    root_residuals.append(abs(C(r,z,a,k)/th-1))
            for z in np.unique(np.r_[0,20,np.geomspace(1,3000,151)]):
                free=C(0,z,a,k);bound=BT*free/(KD+free) if k else 0.
                if k:binding_residuals.append(abs(KON*free*(BT-bound)-KOFF*bound))
                profiles.append(dict(condition=condition,disk=label,depth_nm=z,free_cAMP_nM=free,bound_buffer_nM=0.))
                if k:profiles.append(dict(condition='PDE_buffer',disk=label,depth_nm=z,free_cAMP_nM=free,bound_buffer_nM=bound))
    # Exact stationary reduction, not a numerically approximated transient:
    # B=BT*C/(KD+C) makes association=dissociation; D lap(C)-k C=0.
    rows += [dict(row,condition='PDE_buffer') for row in rows if row['condition']=='PDE']
    contours += [dict(row,condition='PDE_buffer') for row in contours if row['condition']=='PDE']
    save('dimensions.csv',rows);save('contours.csv',contours);save('axial_profiles.csv',profiles)
    changes=[]
    for label in RADII:
        for kh in KHALF:
            baseline=next(r for r in rows if r['condition']=='no_removal' and r['disk']==label and r['Khalf_nM']==kh)
            pde=next(r for r in rows if r['condition']=='PDE' and r['disk']==label and r['Khalf_nM']==kh)
            changes.append(dict(disk=label,Khalf_nM=kh,depth_change_percent=100*(pde['max_depth_nm']/baseline['max_depth_nm']-1),area_change_percent=100*(pde['area_at_20nm_um2']/baseline['area_at_20nm_um2']-1),volume_change_percent=100*(pde['volume_um3']/baseline['volume_um3']-1)))
    save('changes_with_removal.csv',changes)
    baseline_errors=[]
    with (DATA/'Figure6_baseline_reference.csv').open() as f:
        for reference in csv.DictReader(f):
            current=next(r for r in rows if r['condition']=='no_removal' and r['disk']==reference['disk'] and r['Khalf_nM']==float(reference['Khalf_nM']))
            for metric in ['max_depth_nm','width_at_20nm_nm','area_at_20nm_um2','volume_um3']:
                baseline_errors.append(abs(current[metric]/float(reference[metric])-1))
    gates=dict(Figure6_baseline=max(baseline_errors)<1e-8,independent_integral=max(independent_errors)<1e-7,volume_convergence=max(volume_errors)<1e-7,contour_roots=max(root_residuals)<1e-8,steady_buffer_reaction=max(binding_residuals)<1e-8)
    gates={k:bool(v) for k,v in gates.items()}
    verification=dict(max_Figure6_baseline_relative_error=max(baseline_errors),all_gates_pass=all(gates.values()),gates=gates,max_independent_relative_error=max(independent_errors),max_relative_volume_change_129_to_257=max(volume_errors),max_contour_relative_residual=max(root_residuals),max_buffer_net_reaction_nM_s=max(binding_residuals),buffer_profile_equality='Analytical stationary identity under fixed production and free-cAMP-only removal; PDE_buffer contours reuse the exact PDE solution.')
    (DATA/'verification.json').write_text(json.dumps(verification,indent=2))
    params=dict(AC_count=AC_COUNT,per_AC_rate_s=RATE,Q_molecules_s=Q,D_um2_s=D,radii_nm=RADII,removal_s_inverse=K_REMOVE,removal_length_um=float(np.sqrt(D/K_REMOVE)),buffer_total_nM=BT,buffer_Kd_nM=KD,buffer_koff_s_inverse=KOFF,buffer_kon_nM_inverse_s_inverse=KON,response_law='A(C)=C/(K_half+C)',Khalf_nM=KHALF,response_fraction=P,background_nM=0,geometry='Reflecting membrane and unbounded 3D half-space',state='steady',removal_substrate='free cAMP only',buffer='reversible immobile finite-site buffer',fine_contour_nodes=257,coarse_contour_nodes=129)
    (DATA/'parameters.json').write_text(json.dumps(params,indent=2))
    assert verification['all_gates_pass'];print(json.dumps(dict(verification=verification,dimensions=rows,changes=changes),indent=2))
if __name__=='__main__':main()
