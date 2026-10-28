#!/usr/bin/env python3
"""Fully implicit 3D full-sphere finite-site buffer kinetics (new solver).

Backwards Euler in time; nonlinear binding is eliminated analytically inside
each Newton step. The positive-definite free-cAMP Jacobian is solved by CG
with a reusable sparse LU preconditioner. Numerical values are only usable
after comparing at least two time steps and spatial meshes.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator,cg,splu,spsolve

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source_data'/'model_source'))
from fv_sphere import SphereFV,Config

NM=1.6605390671738467
R=10.;A=.268;Q=10000.;D=100.;K=1.;KOFF=1.


def setup(nr,nt,dt,bt_um,kd_nm,k_free=K):
    m=SphereFV(Config(R=R,a=A,Q=Q,D=D,Nr=nr,Nt=nt))
    vol=m.volumes.ravel()
    source=m.source.ravel()*NM
    L=m.stiffness()
    steady=spsolve(L+diags(k_free*vol,format='csc'),source)
    on=KOFF*1000*bt_um/kd_nm
    # Initial Jacobian: small-free-concentration binding state. Actual
    # occupied sites reduce this diagonal, but the LU remains a preconditioner.
    unoccupied_response=on/(1+dt*KOFF)
    fixed_diag=vol*(1/dt+k_free)
    precond=splu(L+diags(fixed_diag+vol*unoccupied_response,format='csc'))
    preconditioner=LinearOperator((len(vol),len(vol)),matvec=precond.solve)
    return dict(m=m,vol=vol,source=source,L=L,steady=steady,
                bt=1000*bt_um,kon=KOFF/kd_nm,dt=dt,
                fixed_diag=fixed_diag,M=preconditioner,k_free=k_free)


def step(problem,c0,b0,stimulus):
    m=problem['m'];v=problem['vol'];L=problem['L'];dt=problem['dt']
    bt=problem['bt'];kon=problem['kon']
    base=problem['fixed_diag']
    rhs=v*c0/dt+ (problem['source'] if stimulus else 0)
    c=c0.copy()
    iterations=0
    for j in range(16):
        den=1+dt*(kon*c+KOFF)
        bound=(b0+dt*kon*bt*c)/den
        deriv=dt*kon*(bt*(1+dt*KOFF)-b0)/(den*den)
        residual=L@c+base*c+v*(bound-b0)/dt-rhs
        if np.linalg.norm(residual)/max(np.linalg.norm(rhs),1)<1e-10:
            break
        J=L+diags(base+v*deriv/dt,format='csc')
        dx,code=cg(J,residual,M=problem['M'],rtol=1e-10,atol=1e-11,
                   maxiter=100,callback=lambda _:None)
        if code:raise ArithmeticError(f'Krylov iteration failed: {code}')
        fraction=1.
        while np.min(c-fraction*dx)<-1e-10:
            fraction*=.5
            if fraction<1e-9:raise ArithmeticError('Newton line search failed')
        c-=fraction*dx
        iterations+=1
    else:raise ArithmeticError('Nonlinear Newton step failed')
    if np.any(c<0):c=np.maximum(c,0.)
    b=(b0+dt*kon*bt*c)/(1+dt*(kon*c+KOFF))
    return c,b,iterations


def run(kd_nm,bt_um,nr=48,nt=96,dt=.02,stop=2.,off=40.,interval=.2,
        profile_depths_um=None,k_free=K):
    p=setup(nr,nt,dt,bt_um,kd_nm,k_free=k_free)
    c=np.zeros_like(p['vol']);b=c.copy()
    rows=[];largest_iter=0;one_second_profile=None
    stride=max(1,round(interval/dt))
    for idx in range(round(stop/dt)+1):
        t=idx*dt
        if idx%stride==0 or idx==round(stop/dt):
            c20,c2=p['m'].axis_from_field(c.reshape(nr,nt),[.02,2.])
            rows.append(dict(t_s=t,kd_nM=kd_nm,sites_uM=bt_um,
                  C20_nM=c20,C2um_nM=c2,
                  near_far_nM=c20-c2,
                  mean_free_nM=c@p['vol']/p['m'].volume,
                  mean_bound_nM=b@p['vol']/p['m'].volume))
        if profile_depths_um is not None and abs(t-1.)<dt/2:
            one_second_profile=p['m'].axis_from_field(
                c.reshape(nr,nt),profile_depths_um)
        if idx==round(stop/dt):break
        c,b,j=step(p,c,b,t<off-1e-10)
        largest_iter=max(largest_iter,j)
    return rows,dict(max_newton_iterations=largest_iter,
        expected_steady_C20_nM=p['m'].axis_from_field(p['steady'].reshape(nr,nt),[.02])[0],
        grid=[nr,nt],dt_s=dt,profile_at_1s_nM=one_second_profile)


if __name__=='__main__':
    for dt in (.04,.02):
        result,meta=run(100.,10.,dt=dt,stop=2.)
        print(dt,meta,result[-1],flush=True)
