"""Finite-duration horizon pulse and independent finite-cut focusing calculation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def integrate_pulse(profile, derivative, tau, azimuth):
    nodes,weights=np.polynomial.legendre.leggauss(96)
    v=(nodes+1)*tau/2
    w=weights*tau/2
    u,du=profile(v),derivative(v)
    norm=float(w @ np.abs(u)**2)
    angular=float(-azimuth*(w @ (u.conj()*du)).imag)
    diss=float(w @ np.abs(du)**2)
    return norm,angular,diss


def rnd(v):
    return round(float(v),12)


def run(data):
    mass,a,tau=data["mass"],data["spin_a"],data["duration"]
    norm,m=data["pulse_norm"],data["azimuthal_mode"]
    root=math.sqrt(mass**2-a*a)
    rp=mass+root
    omega=a/(2*mass*rp)
    kappa=root/(2*mass*rp)
    freq=np.pi/tau
    branches=[]
    for sign in [1,-1]:
        delta=sign*freq
        scale=np.sqrt(2*norm/tau)
        def u(v):
            return scale*np.sin(freq*v)*np.exp(-1j*delta*v)
        def du(v):
            return scale*(freq*np.cos(freq*v)-1j*delta*np.sin(freq*v))*np.exp(-1j*delta*v)
        n,j,d=integrate_pulse(u,du,tau,m)
        assert abs(n-norm)<1e-13
        assert abs(j-m*n*delta)<1e-13
        assert abs(d-2*np.pi*abs(j)/(abs(m)*tau))<1e-13
        nodes,weights=np.polynomial.legendre.leggauss(96)
        v=(nodes+1)*tau/2
        w=weights*tau/2
        theta0=8*np.pi*(w @ (np.exp(-kappa*v)*abs(du(v))**2))
        # Integrate the physical expansion Green function by reversing integration order.
        area=(8*np.pi/kappa)*(w @ ((1-np.exp(-kappa*v))*abs(du(v))**2))
        area_full=8*np.pi*d/kappa
        assert abs(kappa*area+theta0-8*np.pi*d)<1e-13
        assert abs(area/area_full-(1+np.expm1(-kappa*tau)/(kappa*tau)))<1e-12
        branches.append({"phase_shift_sign":sign,"N":rnd(n),"J_H":rnd(j),"E_H":rnd(d+omega*j),
                         "E_H_minus_Omega_J_H":rnd(d),"full_area_linear_order":rnd(area_full),
                         "in_pulse_area_linear_order":rnd(area),"earliest_cut_integrated_expansion":rnd(theta0)})
    nmode=data["dirichlet_modes"]
    modes=np.arange(1,nmode+1)
    coeff=(np.cos(modes*.49)+1j*np.sin(modes*.64))/modes**2
    def general(v):
        return coeff @ np.sin(freq*modes[:,None]*v)
    def derivative(v):
        return (freq*modes*coeff) @ np.cos(freq*modes[:,None]*v)
    n,j,d=integrate_pulse(general,derivative,tau,m)
    bound=j*j/(m*m*n)+freq*freq*n
    assert d>bound
    return {"round":2550,"omega_h":rnd(omega),"kappa":rnd(kappa),"oppositely_detuned_pulses":branches,
            "inside_window_fraction_of_full_area":rnd(1+np.expm1(-kappa*tau)/(kappa*tau)),
            "multicomponent_test":{"norm":rnd(n),"J_H":rnd(j),"dissipation":rnd(d),"norm_calibrated_lower_bound":rnd(bound)}}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    body=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8-sig"))!=result:
            raise SystemExit("2550 mismatch")
    else:
        path.write_bytes(body)
    print("2550",hashlib.sha256(body).hexdigest()[:12])
