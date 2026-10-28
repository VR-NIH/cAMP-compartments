"""Independent analytical references; these are not finite-volume outputs."""
from __future__ import annotations
import numpy as np
from scipy.integrate import quad
from scipy.special import erfc

MOLECULES_UM3_TO_NM = 1.0e24 / 6.02214076e23


def disk_halfspace(z, t=None, D=300.0, Q=5000.0, a=0.5):
    """Flat half-space disk concentration, molecules/um^3, zero far background."""
    z = np.asarray(z, dtype=float)
    if t is None:
        return Q / (np.pi * D * (np.hypot(z, a) + z))
    if t <= 0:
        return np.zeros_like(z)
    def one(x):
        integral = quad(lambda s: erfc(s / np.sqrt(4 * D * t)),
                        x, np.hypot(x, a), epsabs=0, epsrel=1e-11)[0]
        return Q * integral / (np.pi * a*a * D)
    return np.array([one(x) for x in z.flat]).reshape(z.shape)


def cap_coefficients(R=10.0, a=0.5, Q=5000.0, lmax=12000):
    """Legendre coefficients of inward flux J on a cap of projected radius a."""
    mu_cap = np.sqrt(1 - (a/R)**2)
    area = 2 * np.pi * R**2 * (1 - mu_cap)
    J = Q / area
    p = np.empty(lmax + 2)
    p[:2] = 1, mu_cap
    for ell in range(1, lmax + 1):
        p[ell+1] = ((2*ell+1)*mu_cap*p[ell] - ell*p[ell-1])/(ell+1)
    q = np.empty(lmax+1)
    q[0] = Q/(4*np.pi*R*R)
    q[1:] = 0.5*J*(p[:-2] - p[2:])
    return q


def _bessel_series(l, x2):
    """i_l(x)=x^l/(2l+1)!! * S_l(x); return S and x*S'."""
    term = np.ones(np.broadcast_shapes(np.shape(l), np.shape(x2)))
    total = term.copy()
    derivative = np.zeros_like(term)
    for m in range(1, 100):
        term = term * x2/(2*m*(2*l+2*m+1))
        total += term
        derivative += 2*m*term
        if np.max(np.abs(term/total)) < 2e-16:
            return total, derivative
    raise RuntimeError("Modified spherical Bessel series did not converge")


def sphere_axis_steady(z, Da=0.0, R=10.0, a=0.5, D=300.0,
                       Q=5000.0, lmax=12000):
    """Analytical spherical-cap series on the polar axis, molecules/um^3.

    Da=0: zero-volume-mean M0 pseudo-steady excess.
    Da>0: total steady M1 concentration.
    Values here are analytical series evaluations, not historical outputs.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    if np.any((z < 0) | (z > R)) or Da < 0:
        raise ValueError("Require 0 <= z <= R and Da >= 0")
    rho = 1 - z/R
    q = cap_coefficients(R, a, Q, lmax)
    ell = np.arange(lmax+1)
    if Da == 0:
        result = Q/(8*np.pi*D*R) * (rho*rho - 3/5)
        for i, r in enumerate(rho):
            result[i] += (R/D)*np.sum(q[1:]*r**ell[1:]/ell[1:])
        return result
    s_boundary, deriv_boundary = _bessel_series(ell, Da)
    denominator = ell*s_boundary + deriv_boundary
    result = np.empty_like(rho)
    for i, r in enumerate(rho):
        s_inside, _ = _bessel_series(ell, Da*r*r)
        result[i] = (R/D)*np.sum(q*r**ell*s_inside/denominator)
    return result
