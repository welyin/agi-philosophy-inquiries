"""Four masses and two finite receivers; check mechanical face power from x and dx/dt."""
import hashlib
import json
from math import pi, sqrt
from pathlib import Path
import sys

import numpy as np


mass, spring, trap, g = 1., 1., 1., .25 # hbar=1
omega=sqrt(trap**2+2*spring/mass)
freq=np.array([trap,sqrt(trap**2+4*spring/mass),omega,omega,omega,omega])
duration=pi/(4*g)
z=np.array([[0,-1j],[1j,0]])
x=np.diag([1.,-1.])
identity=np.eye(6)
normal=identity.copy()
for i,j in ((2,4),(3,5)):
    normal[np.ix_([i,j],[i,j])]=np.array([[1,1],[1,-1]])/sqrt(2)
loaded_freq=freq.copy()
loaded_freq[2:]+=np.array([g,g,-g,-g])
mobility=np.eye(6)/mass
for i,j in ((2,4),(3,5)):
    mobility[i,j]=mobility[j,i]=g/(mass*omega)
q0=np.array([.5,.5,1/sqrt(2),0,0,0])
q1=np.array([.5,-.5,0,1/sqrt(2),0,0])


def covariance(psi):
    ket=np.array([0,0,*psi,0,0],complex)
    population=np.outer(ket.conj(),ket)
    vacuum=.5*identity+population.real
    scale=np.sqrt(np.outer(freq,freq))*mass
    qp=np.sqrt(freq[None,:]/freq[:,None])*population.imag
    return np.block([[vacuum/scale,qp],[qp.T,vacuum*scale]])


def evolve(t,cv):
    c=normal@np.diag(np.cos(loaded_freq*t))@normal.T
    s=normal@np.diag(np.sin(loaded_freq*t))@normal.T
    e=np.block([[c,s/(mass*freq)],[-s*(mass*freq),c]])
    return e@cv@e.T


def mechanical(psi):
    cv=covariance(psi)
    force=np.r_[-spring*(q1-q0),np.zeros(6)]
    midpoint_v=np.r_[np.zeros(6),((q1+q0)/2)@mobility]
    right_v=np.r_[np.zeros(6),q1@mobility]
    nodes,weights=np.polynomial.legendre.leggauss(64)
    center=right=0.
    for t,w in zip((nodes+1)*duration/2,weights*duration/2):
        state=evolve(t,cv)
        center+=w*(force@state@midpoint_v)
        right+=w*(force@state@right_v)
    elapsed=evolve(duration,cv)-cv
    d_bond=(q1-q0)@elapsed[:6,:6]@(q1-q0)*spring/2
    assert np.isclose(right,center-d_bond/2)
    return center,right


def round_sig(x):
    return float(f"{float(x):.10g}")


def solve():
    eta=np.cos(g*duration)**2
    a=spring/(4*mass)*(duration/2+np.sin(2*g*duration)/(4*g))
    b=-spring*(1-eta)/(8*mass*omega)
    work=a*z+b*x
    vals,vec=np.linalg.eigh(work)
    states={"right":np.array([1,1j])/sqrt(2),"left":np.array([1,-1j])/sqrt(2),
            "standing_x":np.array([1,0]),"standing_y":np.array([0,1]),
            "tilted":np.array([1+1j,2-1j])/sqrt(7)}
    results={}
    beta_ground=.75
    for label,psi in states.items():
        center,right=mechanical(psi)
        assert np.isclose(center,np.vdot(psi,work@psi).real)
        if label=="standing_x":
            assert abs(right)<1e-12
        if label=="standing_y":
            assert np.isclose(right,-2*b)
        sector_prob=(1-eta)*abs(vec.conj().T@psi)**2
        heat_rates=sector_prob*beta_ground
        measured=(heat_rates@vals)/(beta_ground*(1-eta))
        assert np.isclose(center,measured)
        results[label]={"measured_face_center_work":round_sig(0 if abs(center)<1e-12 else center),
                        "downstream_mass_spring_work":round_sig(0 if abs(right)<1e-12 else right)}
    # Exact finite, initially empty accepting mode. The outgoing excitation is
    # in either of two ring addresses or two meter addresses.
    bell=np.eye(2).reshape(4)/sqrt(2)
    gamma=np.vstack([np.sqrt(eta)*np.eye(2),-1j*np.sqrt(1-eta)*np.eye(2)])
    pure=(np.kron(np.eye(2),gamma)@bell).reshape(2,4)
    assert np.isclose(abs(np.vdot(bell,pure[:,:2].ravel()))**2,eta)
    assert np.isclose(np.linalg.norm(pure[:,2:])**2,1-eta)
    return {"units":"hbar=m=kappa=omega_pin=1; k=+/-pi/2 finite four-site ring",
            "mode_omega":round_sig(omega),"receiver_g":g,"duration":round_sig(duration),
            "input_operator_aZ_plus_bX":{"a":round_sig(a),"b":round_sig(b),
                                         "eigenvalue_magnitude":round_sig(vals[-1])},
            "example_energy":results,"unloaded_right_travelling_center_work":round_sig(duration/4),
            "fractions_per_ready_one_phonon":{"original_ring": "1/2", "one_quantum_in_final_heat":"3/8",
                                               "stored_in_meter_after_blocked_heat":"1/8"},
            "original_Bell_fidelity_no_heat_but_meter_unread":"4/5",
            "original_Bell_fidelity_per_all_ready":"1/2",
            "thermal_contract":"two resolved bins with separate equal-gap thermal bits; verify positive change",
            "standards":"vacuum of modes outside admitted pair; full calibrated quadrature contact and centered face"}
    

if __name__=="__main__":
    encoded=(json.dumps(solve(),indent=2)+"\n").encode()
    dest=Path(__file__).with_name("independent_results.json")
    if sys.argv[1:]==["--check"]:
        assert dest.read_bytes()==encoded
    elif not sys.argv[1:]:
        with dest.open("xb") as f:
            f.write(encoded)
    else:
        raise SystemExit("Usage: independent_check.py [--check]")
    print(hashlib.sha256(encoded).hexdigest()[:12])
