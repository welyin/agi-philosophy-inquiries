"""Two original Raman clocks, a finite swap partner, and controlled angular work."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def clock(phi):
    h=np.diag([0.,0.,4.,4.]).astype(complex)
    for i,j,g in ((0,2,.55),(1,2,.55),(1,3,.35),(3,0,.35*np.exp(1j*phi))):
        h[i,j]=g
        h[j,i]=np.conj(g)
    return h


def pair(x,track,j):
    eye=np.eye(4)
    swap=np.eye(16)[np.arange(16).reshape(4,4).T.ravel()]
    return np.kron(clock(np.pi/2+x),eye)+np.kron(eye,clock(np.pi/2+track*x))+j*(np.eye(16)-swap)


def free(e,t):
    return e[0]-t*math.log(np.sum(np.exp(-(e-e[0])/t)))


def difference(fun,d):
    return (-fun(2*d)+16*fun(d)-30*fun(0.)+16*fun(-d)-fun(-2*d))/(12*d*d)


def run():
    j=.04
    out=[]
    for track in (-1,0,1):
        h0=pair(0.,track,j)
        e,v=np.linalg.eigh(h0)
        hop=np.zeros((4,4),complex)
        hop[3,0]=-.35
        hop[0,3]=-.35
        force=np.kron(hop,np.eye(4))+track*np.kron(np.eye(4),hop)
        groups=np.split(np.arange(len(e)),np.flatnonzero(np.diff(e)>1e-9)+1)
        slope=np.concatenate([np.linalg.eigvalsh(v[:,g].conj().T@force@v[:,g]) for g in groups])
        for temp in (.04,.12,.5):
            pop=np.exp(-(e-e[0])/temp)
            pop/=pop.sum()
            spec=lambda x:np.linalg.eigvalsh(pair(x,track,j))
            iso=difference(lambda x:free(spec(x),temp),.0008)
            frozen=difference(lambda x:pop@spec(x),.0008)
            cost=(pop@slope**2-(pop@slope)**2)/temp
            assert abs(frozen-iso-cost)<3e-7
            bias=.05
            h=pair(bias,track,j)
            e1,v1=np.linalg.eigh(h)
            transfer=v.conj().T@v1
            u=(transfer*np.exp(-8j*e1)[None,:])@transfer.conj().T
            cyclic=e@(abs(u)**2@pop-pop)
            sudden=np.real(pop@np.diag(v.conj().T@(h-h0)@v))
            out.append(dict(reference_tracking=track,temperature=temp,isothermal_curvature=iso,
                            spectrally_frozen_curvature=frozen,thermal_force_variance_over_T=cost,
                            sudden_step_work=sudden,closed_pulse_work=cyclic))
    finite_cap=[]
    for b in (0.,1.,4.):
        t=.5
        c=1./(4*t*t*math.cosh(1/(2*t))**2)
        finite_cap.append(dict(partner_to_clock_thermal_capacity=b,temperature=t,
                               finite_partner_reduction_for_fixed_reference=t*c*b/(1+b),
                               finite_partner_reduction_for_comoving_reference=0.))
    return dict(swap=j,theta0=0.,baseline_each_loop_phase=np.pi/2,cycle_theta_step=.05,cycle_hold=8.,
                dimension=16,physical_particles=2,rows=out,ideal_scaling_qubit_contrast=finite_cap)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b):compare(p,q)
    else:assert math.isclose(a,b,rel_tol=3e-6,abs_tol=8e-8),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3472 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
