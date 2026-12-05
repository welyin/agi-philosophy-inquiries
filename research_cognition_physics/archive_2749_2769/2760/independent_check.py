"""Independent midpoint quadrature for the two finite clock windows and recoil poles."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def energy(m,p):
    return np.sqrt(m*m+p@p)


def response(omega,delta,damp,time):
    return omega*(-np.expm1((-damp+1j*delta)*time))/(delta+1j*damp)


def direct(omega,delta,damp,time,count=20000):
    # Integrate with actual times, with no use of the analytic pole.
    times=(np.arange(count)+.5)*time/count
    plus=-1j*omega*time/count*np.exp((-damp+1j*delta)*times).sum()
    minus=-1j*omega*time/count*np.exp((-damp-1j*delta)*times).sum()
    return plus,minus


def evaluate():
    rng=np.random.default_rng(2760)
    checks=0
    for it in range(100):
        p=rng.normal(size=3)*rng.uniform(.1,3.0)
        n=rng.normal(size=3)
        n/=np.linalg.norm(n)
        omega,damp,time=rng.uniform(.018,.12),rng.uniform(.02,.07),rng.uniform(6,18)
        ma,mb=rng.uniform(.8,2.),rng.uniform(.8,2.)
        if it%2==0:
            mb=ma
        delta=omega+energy(mb,p-omega*n)-energy(ma,p)
        analytic=response(omega,delta,damp,time)
        plus,minus=direct(omega,delta,damp,time)
        assert abs(plus-analytic)<2e-8 and abs(minus+analytic.conjugate())<2e-8
        if ma==mb:
            d=1-n@p/energy(ma,p)
            correction=delta-omega*d
            assert -1e-14<=correction<=omega*omega/(2*ma)+1e-14
            bound=(omega/(2*ma)+damp/omega)/d**2+np.exp(-damp*time)/d
            assert abs(analytic-1/d)<=bound+1e-12
        else:
            gap=abs(energy(mb,p)-energy(ma,p))
            if gap>2*omega:
                bound=omega*(1+np.exp(-damp*time))/(gap-2*omega)
                assert abs(analytic)<=bound
        checks+=1
    ma,mb=1.6,1.2
    resonance_frequency=(ma*ma-mb*mb)/(2*ma)
    omega=resonance_frequency
    delta=omega+np.sqrt(mb*mb+omega*omega)-ma
    assert abs(delta)<1e-13
    damp,time=.015,280.
    peak=response(omega,delta,damp,time)
    plus,_=direct(omega,delta,damp,time,100000)
    assert abs(peak-plus)<5e-8
    masses=np.array([1.2,1.2,1.9])
    p=np.array([.18,.59,-.23])
    n=np.array([0.,0.,1.])
    omega,damp,time=.008,.00008,100000.
    vertex=np.array([[.3,.7j,.4],[-.7j,-.2,.2j],[.4,-.2j,.9]])
    obs=np.empty_like(vertex)
    for b in range(3):
        for a in range(3):
            mismatch=omega+energy(masses[b],p-omega*n)-energy(masses[a],p)
            obs[b,a]=vertex[b,a]*response(omega,mismatch,damp,time)
    internal=np.array([[1,1j,0],[1j,1,0],[0,0,np.sqrt(2)]],complex)/np.sqrt(2)
    rotated=internal@vertex@internal.conj().T
    observed_rotated=np.empty_like(vertex)
    for b in range(3):
        for a in range(3):
            mismatch=omega+energy(masses[b],p-omega*n)-energy(masses[a],p)
            observed_rotated[b,a]=rotated[b,a]*response(omega,mismatch,damp,time)
    assert np.linalg.norm(observed_rotated-internal@obs@internal.conj().T)<1e-12
    assert abs(obs[0,1])>.4 and abs(obs[0,2])<.02
    return {"round":2760,"real_window_quadratures_two_per_kinematic_case":checks,
            "exact_recoil_resonance_frequency":round(resonance_frequency,8),
            "resonant_future_abs_amplitude":round(float(abs(peak)),8),
            "degenerate_offdiagonal_abs_response":round(float(abs(obs[0,1])),8),
            "gapped_offdiagonal_abs_response":round(float(abs(obs[0,2])),8),
            "independent_internal_basis_rotation_covariance":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        assert out.read_bytes()==raw
    else:
        out.write_bytes(raw)
    print("2760 independent verified",hashlib.sha256(raw).hexdigest()[:12])
