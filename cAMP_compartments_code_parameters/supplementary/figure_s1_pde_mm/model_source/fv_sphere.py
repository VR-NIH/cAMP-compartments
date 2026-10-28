"""Conservative axisymmetric 3D finite-volume diffusion in a full sphere.

New implementation. Uniform D and first-order removal only (M0/M1).
All angular and radial discrete modes are retained. Exact exponential response
to a constant source eliminates an adjustable time step in the main solver.
This is a diagonalization of a finite-volume operator, not a truncated
continuum spherical spectral solver or an analytic/numerical splice.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import diags, kron


@dataclass(frozen=True)
class Config:
    R: float = 10.0
    a: float = 0.5
    Q: float = 5000.0
    D: float = 300.0
    Nr: int = 96
    Nt: int = 192
    radial_power: float = 2.0
    angular_power: float = 2.0


def response_factor(eigenvalue, t):
    """(1-exp(-eigenvalue*t))/eigenvalue, including the exact zero mode."""
    eigenvalue = np.asarray(eigenvalue)
    t = np.atleast_1d(t)
    rates = eigenvalue[..., None]
    out = np.empty(np.broadcast_shapes(rates.shape, t.shape))
    np.divide(-np.expm1(-rates*t), rates, out=out, where=rates != 0)
    return np.where(rates == 0, t, out)


class SphereFV:
    def __init__(self, cfg=Config()):
        self.cfg = cfg
        if not (0 < cfg.a < cfg.R and cfg.Q > 0 and cfg.D > 0):
            raise ValueError("Require 0<a<R and Q,D>0")
        u = np.linspace(0, 1, cfg.Nr+1)
        self.rf = cfg.R*(1-(1-u)**cfg.radial_power)
        self.rc = (self.rf[:-1]+self.rf[1:])/2
        self.dr = np.diff(self.rf)
        self.wr = np.diff(self.rf**3)/3
        self.sqrt_wr = np.sqrt(self.wr)
        theta = np.pi*np.linspace(0, 1, cfg.Nt+1)**cfg.angular_power
        self.muf = np.cos(theta)
        self.muc = (self.muf[:-1]+self.muf[1:])/2
        self.wmu = -np.diff(self.muf)
        self.volumes = 2*np.pi*self.wr[:, None]*self.wmu[None, :]
        self.volume = self.volumes.sum()
        self.mu_cap = np.sqrt(1-(cfg.a/cfg.R)**2)
        self.cap_area = 2*np.pi*cfg.R**2*(1-self.mu_cap)
        self.J = cfg.Q/self.cap_area
        # Exact overlap in mu, including partial cells at the cap rim.
        overlap = np.maximum(0, self.muf[:-1]-np.maximum(self.muf[1:], self.mu_cap))
        self.source = np.zeros((cfg.Nr, cfg.Nt))
        self.source[-1] = 2*np.pi*cfg.R**2*self.J*overlap

        ar = self.rf[1:-1]**2/np.diff(self.rc)
        self.kr_diag = np.r_[ar, 0]+np.r_[0, ar]
        self.kr_off = -ar
        at = (1-self.muf[1:-1]**2)/(self.muc[:-1]-self.muc[1:])
        self.ht_diag = np.r_[at, 0]+np.r_[0, at]
        self.ht_off = -at
        angular_diag = self.ht_diag/self.wmu
        angular_off = self.ht_off/np.sqrt(self.wmu[:-1]*self.wmu[1:])
        lam, evec = eigh_tridiagonal(angular_diag, angular_off, lapack_driver="stev")
        self.raw_angular_zero = float(lam[0])
        lam[0] = 0.0  # Known conservative constant mode, roundoff only.
        self.angular_eigenvalues = lam
        self.angular_vectors = evec/np.sqrt(self.wmu[:, None])
        self.angular_zero_shape_error = float(np.ptp(self.angular_vectors[:, 0]))
        forcing_angular = self.angular_vectors.T @ (self.source[-1]/(2*np.pi))

        self.rates = np.empty((cfg.Nt, cfg.Nr))
        self.radial_vectors = np.empty((cfg.Nt, cfg.Nr, cfg.Nr))
        self.forcing = np.empty((cfg.Nt, cfg.Nr))
        roff = cfg.D*self.kr_off/np.sqrt(self.wr[:-1]*self.wr[1:])
        for mode in range(cfg.Nt):
            rdiag = cfg.D*(self.kr_diag + lam[mode]*self.dr)/self.wr
            rates, vectors = eigh_tridiagonal(rdiag, roff, lapack_driver="stev")
            if mode == 0:
                self.raw_radial_zero = float(rates[0])
                rates[0] = 0.0
            self.rates[mode] = rates
            self.radial_vectors[mode] = vectors
            self.forcing[mode] = vectors[-1]*forcing_angular[mode]/self.sqrt_wr[-1]
        if np.min(self.rates) < 0:
            raise RuntimeError("Unexpected negative nonzero diffusion eigenvalue")
        self._mean_weights = self._linear_observation(self.wr/self.wr.sum(), self.wmu/self.wmu.sum())

    def stiffness(self):
        kr = diags([self.kr_off, self.kr_diag, self.kr_off], [-1, 0, 1])
        ht = diags([self.ht_off, self.ht_diag, self.ht_off], [-1, 0, 1])
        return (2*np.pi*self.cfg.D*(
            kron(kr, diags(self.wmu)) + kron(diags(self.dr), ht))).tocsc()

    def coefficients(self, times=None, k=0.0):
        if k < 0:
            raise ValueError("Removal rate must be nonnegative")
        if times is not None:
            return self.forcing[..., None]*response_factor(self.rates+k, np.asarray(times))
        denominator = self.rates+k
        result = np.zeros_like(denominator)
        np.divide(self.forcing, denominator, out=result, where=denominator > 0)
        # At k=0 the zero mode is excluded: this is the pseudo-steady excess.
        return result[..., None]

    def field(self, times=None, k=0.0):
        coeff = self.coefficients(times, k)
        transformed = np.einsum("lij,ljt->lit", self.radial_vectors, coeff, optimize=True)
        transformed /= self.sqrt_wr[None, :, None]
        return np.einsum("lit,ql->iqt", transformed, self.angular_vectors, optimize=True)

    def mean(self, times=None, k=0.0):
        coeff = self.coefficients(times, k)
        return self._mean_weights @ coeff.reshape(-1, coeff.shape[-1])

    def _linear_observation(self, hr, at):
        angular = at @ self.angular_vectors
        index = np.flatnonzero(hr)
        radial = np.einsum("i,lij->lj", hr[index]/self.sqrt_wr[index], self.radial_vectors[:, index, :], optimize=True)
        return (angular[:, None]*radial).ravel()

    def axis_weights(self):
        at = np.zeros(self.cfg.Nt)
        fraction = (1-self.muc[0])/(self.muc[0]-self.muc[1])
        at[:2] = 1+fraction, -fraction
        return at

    def radial_weights(self, z):
        """Linear radial interpolation; quadratic surface extrapolation with BC."""
        if not 0 <= z <= self.cfg.R-self.rc[0]:
            raise ValueError("Observation outside radial-center range")
        hr = np.zeros(self.cfg.Nr)
        depths = self.cfg.R-self.rc[-2:]
        if z < depths[-1]:
            h1, h0 = depths
            denom = h1*h1-h0*h0
            hr[-1] = (h1*h1-z*z)/denom
            hr[-2] = (z*z-h0*h0)/denom
            slope = -self.J/self.cfg.D
            offset = slope*(z - hr[-1]*h0 - hr[-2]*h1)
            return hr, offset
        r = self.cfg.R-z
        right = min(int(np.searchsorted(self.rc, r)), self.cfg.Nr-1)
        left = max(0, right-1)
        if left == right:
            hr[left] = 1
        else:
            f = (r-self.rc[left])/(self.rc[right]-self.rc[left])
            hr[left], hr[right] = 1-f, f
        return hr, 0.0

    def sample_axis(self, z, times=None, k=0.0, excess=False):
        z = np.atleast_1d(z)
        coeff = self.coefficients(times, k)
        result = []
        at = self.axis_weights()
        for distance in z:
            hr, offset = self.radial_weights(float(distance))
            weights = self._linear_observation(hr, at)
            result.append(weights @ coeff.reshape(-1, coeff.shape[-1]) + offset)
        result = np.asarray(result)
        if excess:
            result -= self.mean(times, k)[None, :]
        return result

    def axis_from_field(self, field, z):
        """Same observations for independently solved full-grid fields."""
        along_radius = np.asarray(field) @ self.axis_weights()
        out = []
        for distance in np.atleast_1d(z):
            hr, offset = self.radial_weights(float(distance))
            out.append(hr @ along_radius + offset)
        return np.asarray(out)

    def boundary_slope_from_interior(self, k=0.0):
        """Independent one-sided derivative from three interior radial centers."""
        field = self.field(k=k)[..., 0]
        axis = field @ self.axis_weights()
        z = self.cfg.R-self.rc[-3:]
        scale = z.max()
        polynomial = np.polynomial.polynomial.polyfit(z/scale, axis[-3:], 2)
        return polynomial[1]/scale
