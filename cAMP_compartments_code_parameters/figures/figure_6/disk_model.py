"""Steady uniform-disk source in a reflecting three-dimensional half-space.
Distances in nm, concentrations in nM. No removal or imposed background.
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import ellipe, ellipk
RATE_PER_AC_S = 50.0
D_UM2_S = 100.0
REFERENCE_COUNT = 10
REFERENCE_RADIUS_NM = 30.0
NM_PER_MOLECULE_UM3 = 1e24/6.02214076e23

def compact_radius_nm(count):
    return REFERENCE_RADIUS_NM*np.sqrt(count/REFERENCE_COUNT)


def reference_surface_nm(count):
    a_um=compact_radius_nm(count)*1e-3
    q=count*RATE_PER_AC_S
    return q*NM_PER_MOLECULE_UM3/(np.pi*D_UM2_S*a_um)


def membrane_disk_integral_nm(r,a):
    """Exact in-plane disk integral of 1/distance (length units: nm)."""
    if r==0:
        return 2*np.pi*a
    if r<=a:
        return 4*a*ellipe((r/a)**2)
    m=(a/r)**2
    return 4*r*(ellipe(m)-(1-m)*ellipk(m))


def concentration_nm(count,r,a,z):
    """Radial solution for a spatially averaged disk in reflecting half-space."""
    prefactor=reference_surface_nm(count)*compact_radius_nm(count)/(2*np.pi*a*a)
    if r==0:
        return reference_surface_nm(count)*compact_radius_nm(count)/(np.hypot(a,z)+z)
    if z==0:
        return prefactor*membrane_disk_integral_nm(r,a)

    def integrand(s):
        dist=np.hypot(r+s,z)
        return 4*s*ellipk(4*r*s/dist**2)/dist

    radial=quad(integrand,0,a,points=[min(a,r)],epsrel=1e-9)[0]
    return prefactor*radial


