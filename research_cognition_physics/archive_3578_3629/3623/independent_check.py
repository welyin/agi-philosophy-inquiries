"""Sharp response envelopes and a finite, closed force-readout pulse."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
A,B,MU=.25,1.,.6
CHI,XI,OMEGA=1.,1.,.6
T,AMPLITUDE=9.,.004
LO_TOUCH=np.sqrt(1+A*A)-A
HI_TOUCH=np.sqrt(1+B*B)-B
X=np.array([A,HI_TOUCH,MU,LO_TOUCH,B])
GAPS=1/X


def two_point(i,j):
    if i==j:
        w=np.zeros(len(X));w[i]=1
        return w
    w=np.zeros(len(X))
    w[i]=(X[j]-MU)/(X[j]-X[i])
    w[j]=1-w[i]
    return w


def finite_drive(f,steps,amp):
    h0=np.diag(np.r_[0,GAPS])
    force=np.zeros_like(h0)
    force[0,1:]=f
    force[1:,0]=f
    state=np.zeros(len(X)+1,complex)
    state[0]=1
    dt=T/steps
    x_prev=0.
    work=0.
    for j in range(steps):
        x=amp*np.exp(XI*(-T+(j+.5)*dt))
        work-=(x-x_prev)*np.vdot(state,force@state).real
        energy,v=np.linalg.eigh(h0-x*force)
        state=v@(np.exp(-1j*energy*dt)*(v.T@state))
        x_prev=x
    read=np.vdot(state,force@state).real
    work+=x_prev*read  # last instantaneous unload, no state change
    deposited=GAPS@abs(state[1:])**2
    np.testing.assert_allclose(deposited,work,atol=4e-14)
    return read/amp,deposited


def sample(i,j):
    weights=two_point(i,j)
    f=np.sqrt(CHI*weights*GAPS/2)
    np.testing.assert_allclose(2*np.sum(f*f/GAPS),CHI)
    np.testing.assert_allclose(np.sum(f*f/GAPS**2),CHI*MU/2)
    spec=CHI*(weights@(1/(1+(XI*X)**2)))
    real=CHI*(weights@(1/(1-(OMEGA*X)**2)))
    finite=2*np.sum(f*f*(GAPS-np.exp(-XI*T)*(XI*np.sin(GAPS*T)+GAPS*np.cos(GAPS*T)))/(XI**2+GAPS**2))
    linear_work=AMPLITUDE**2*np.sum(f*f*GAPS*abs(1-np.exp(-(XI+1j*GAPS)*T))**2/(XI**2+GAPS**2))
    a=finite_drive(f,1024,AMPLITUDE)
    b=finite_drive(f,2048,-AMPLITUDE)
    np.testing.assert_allclose(a,b,atol=5e-6,rtol=0)
    return dict(weights=weights.tolist(),force_vertices=f.tolist(),static_chi=CHI,overlap_metric=CHI*MU/2,
                induced_inertia=CHI*(weights@(X*X)),laplace_response=spec,
                real_subgap_response=real,linear_finite_force_per_amplitude=finite,
                finite_force_per_amplitude=b[0],deposited_energy=b[1],linear_deposited_energy=linear_work,
                step_doubling_force_change=abs(a[0]-b[0]))


def compute():
    cases={label:sample(i,j) for label,i,j in
           (("laplace_lower",0,3),("laplace_upper",1,4),("real_lower",2,2),("real_upper",0,4))}
    # The two extrema are also recovered by testing every positive two-point
    # distribution on a dense mesh including both exact tangent contacts.
    grid=np.unique(np.r_[np.linspace(A,B,501),X])
    l=grid[grid<MU,None]
    h=grid[grid>MU][None,:]
    w=(h-MU)/(h-l)
    f=lambda x:1/(1+x*x)
    candidates=w*f(l)+(1-w)*f(h)
    np.testing.assert_allclose(candidates.min(),cases["laplace_lower"]["laplace_response"])
    np.testing.assert_allclose(candidates.max(),cases["laplace_upper"]["laplace_response"])
    return dict(gaps=GAPS.tolist(),inverse_gap_mean=MU,static_chi=CHI,xi=XI,omega=OMEGA,
                pulse_length=T,amplitude=AMPLITUDE,truncation_error_bound=B/A*np.exp(-XI*T),
                cases=cases)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=compute()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3623 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
