"""Calculate full radial concentration fields and effector half-response regions."""
from pathlib import Path
import csv,json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad,simpson
from scipy.optimize import brentq
from scipy.special import ellipk
import disk_model as dm
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data'
COUNT=200;LEVELS=[50.,100.,150.];FRACTIONS=[.5,.2];PROBE=20.
RADII={'compact':float(dm.compact_radius_nm(COUNT)),'wide':float(2*dm.compact_radius_nm(COUNT))}
def save(name,rows):
    with (DATA/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def radial_extent(a,z,k):
    if dm.concentration_nm(COUNT,0,a,z)<=k:return 0.
    length=dm.reference_surface_nm(COUNT)*dm.compact_radius_nm(COUNT)/k
    return brentq(lambda r:dm.concentration_nm(COUNT,r,a,z)-k,0,3*length,xtol=1e-8)
def contour(a,k,n):
    peak=dm.concentration_nm(COUNT,0,a,0);f=k/peak
    zmax=a*(1-f*f)/(2*f)
    theta=np.linspace(0,np.pi/2,n);z=zmax*np.sin(theta)
    r=np.array([radial_extent(a,zz,k) if i<n-1 else 0. for i,zz in enumerate(z)])
    v=simpson(np.pi*r*r*zmax*np.cos(theta),x=theta)*1e-9
    return z,r,v,zmax
def grid(a,rx,zz):
    roots,weights=leggauss(256);s=(a/2)*(roots+1);ws=(a/2)*weights
    prefactor=dm.reference_surface_nm(COUNT)*dm.compact_radius_nm(COUNT)/(2*np.pi*a*a)
    out=np.empty((len(zz),len(rx)));out[0]=[dm.concentration_nm(COUNT,float(r),a,0) for r in rx]
    rr=rx[None,:,None];ss=s[None,None,:]
    for start in range(1,len(zz),12):
        stop=min(start+12,len(zz));z=zz[start:stop,None,None];dist=np.sqrt((rr+ss)**2+z*z)
        kernel=4*ss*ellipk(4*rr*ss/dist**2)/dist
        out[start:stop]=prefactor*np.sum(kernel*ws[None,None,:],axis=-1)
    return out
def main():
    DATA.mkdir(exist_ok=True)
    cases=[];contours=[];verrors=[];rooterrors=[];residuals=[];integralerrors=[];griderrors=[]
    rx=np.arange(0.,651.,5.);zz=np.arange(0.,551.,5.);arrays={}
    for label,a in RADII.items():
        arr=grid(a,rx,zz);arrays[label]=arr
        for z in [0,5,20,80,200,400]:
            for r in [0,100,200,300,500]:
                griderrors.append(abs(arr[int(z/5),int(r/5)]/dm.concentration_nm(COUNT,r,a,z)-1))
        # Independent integration over source angle and radius at off-membrane points.
        prefactor=dm.reference_surface_nm(COUNT)*dm.compact_radius_nm(COUNT)/(2*np.pi*a*a)
        for r,z in [(0,20),(.5*a,20),(a,20),(2*a,80)]:
            val=prefactor*quad(lambda s:s*quad(lambda theta:1/np.sqrt(r*r+s*s-2*r*s*np.cos(theta)+z*z),0,2*np.pi,epsabs=1e-10,epsrel=1e-10)[0],0,a,epsabs=1e-9,epsrel=1e-9)[0]
            integralerrors.append(abs(val/dm.concentration_nm(COUNT,r,a,z)-1))
        for fraction in FRACTIONS:
            for k in LEVELS:
                threshold=k*fraction/(1-fraction)
                z,r,v,zmax=contour(a,threshold,257);_,_,vc,_=contour(a,threshold,129);verrors.append(abs(v/vc-1))
                zroot=brentq(lambda depth:dm.concentration_nm(COUNT,0,a,depth)-threshold,0,5000)
                rooterrors.append(abs(zroot/zmax-1))
                peak=dm.concentration_nm(COUNT,0,a,0);r20=radial_extent(a,PROBE,threshold)
                cases.append(dict(response_fraction=fraction,half_response_nM=k,contour_cAMP_nM=threshold,disk=label,disk_radius_nm=a,AC_count=COUNT,output_molecules_s=COUNT*dm.RATE_PER_AC_S,center_surface_nM=peak,threshold_to_source_peak_f=threshold/peak,response_width_at_20nm_nm=2*r20,response_area_at_20nm_um2=np.pi*(r20/1000)**2,maximum_response_depth_nm=zmax,responding_volume_um3=v))
                for zi,ri in zip(z,r):
                    contours.append(dict(response_fraction=fraction,disk=label,half_response_nM=k,contour_cAMP_nM=threshold,depth_nm=zi,radius_nm=ri))
                    residuals.append(abs(dm.concentration_nm(COUNT,ri,a,zi)/threshold-1))
    cases.sort(key=lambda row:(-row['response_fraction'],row['half_response_nM'],row['disk']))
    save('functional_domains.csv',cases);save('contours.csv',contours)
    np.savez_compressed(DATA/'concentration_fields.npz',radius_nm=rx,depth_nm=zz,**arrays)
    profiles=[];probes=[];response_levels=[]
    for label,a in RADII.items():
        for z in np.unique(np.r_[np.linspace(0,550,551),20,220]):
            c=dm.concentration_nm(COUNT,0,a,z)
            profiles.append(dict(disk=label,depth_nm=z,cAMP_nM=c,response_K100=c/(100+c)))
        for z in [0,20,220]:
            c=dm.concentration_nm(COUNT,0,a,z);probes.append(dict(disk=label,depth_nm=z,cAMP_nM=c,response_K100=c/(100+c)))
        for frac in [.2,.5,.8]:
            threshold=100*frac/(1-frac);peak=dm.concentration_nm(COUNT,0,a,0);f=threshold/peak
            response_levels.append(dict(disk=label,Khalf_nM=100,fraction=frac,threshold_nM=threshold,axial_depth_nm=a*(1-f*f)/(2*f) if f<1 else '',reached_at_source=f<1))
    save('axial_response.csv',profiles);save('response_probes.csv',probes);save('response_level_sensitivity.csv',response_levels)
    comps=[]
    for fraction in FRACTIONS:
        for k in LEVELS:
            c=next(r for r in cases if r['disk']=='compact' and r['half_response_nM']==k and r['response_fraction']==fraction);w=next(r for r in cases if r['disk']=='wide' and r['half_response_nM']==k and r['response_fraction']==fraction)
            comps.append(dict(response_fraction=fraction,Khalf_nM=k,area_change_percent=100*(w['response_area_at_20nm_um2']/c['response_area_at_20nm_um2']-1),depth_change_percent=100*(w['maximum_response_depth_nm']/c['maximum_response_depth_nm']-1),volume_change_percent=100*(w['responding_volume_um3']/c['responding_volume_um3']-1)))
    save('comparisons.csv',comps)
    gates=dict(grid_vs_adaptive=max(griderrors)<1e-7,independent_two_dimensional_integral=max(integralerrors)<1e-7,volume_convergence=max(verrors)<1e-7,axial_root=max(rooterrors)<1e-10,contour_residual=max(residuals)<1e-8)
    gates={k:bool(v) for k,v in gates.items()}
    report=dict(all_gates_pass=all(gates.values()),gates=gates,maximum_grid_relative_error=max(griderrors),maximum_independent_integral_relative_error=max(integralerrors),maximum_volume_relative_change_129_to_257=max(verrors),maximum_axial_root_relative_error=max(rooterrors),maximum_contour_relative_residual=max(residuals))
    (DATA/'verification.json').write_text(json.dumps(report,indent=2))
    (DATA/'parameters.json').write_text(json.dumps(dict(active_AC_count=COUNT,per_AC_output_s=dm.RATE_PER_AC_S,total_output_s=COUNT*dm.RATE_PER_AC_S,D_um2_s=dm.D_UM2_S,source_radii_nm=RADII,half_activation_nM=LEVELS,fractional_response_contours=FRACTIONS,response_law='A(C)=C/(K_half+C)',probe_depth_nm=PROBE,background_nM=0,removal_s_inverse=0,geometry='Uniform disk on reflecting plane; unbounded 3D half-space',grid_spacing_nm=5,radial_quadrature_nodes=256,contour_nodes=257,coarse_contour_nodes=129),indent=2))
    assert report['all_gates_pass'];print(json.dumps(dict(verification=report,comparisons=comps,probes=probes),indent=2))
if __name__=='__main__':main()
