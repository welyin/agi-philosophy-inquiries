"""Autonomous angular recoil, transfer of entanglement and exterior clock sidebands."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def operators(cfg):
    p=cfg["dimensionless"]
    states=[(m,l) for m in p["spin_states"] for l in p["rotor_states"]]
    n=len(states)
    flip=np.zeros((n,n),complex)
    for col,(m,l) in enumerate(states):
        target=(-m,l+2*m)
        flip[states.index(target) if target in states else col,col]=1
    phase=np.diag([np.exp(1j*m*math.acos(p["cos_theta"])) for m,l in states])
    second=phase@flip
    h=np.zeros((4*n,4*n),complex)
    for i,j,gate in ((0,1,flip),(1,3,second),(0,2,second),(2,3,flip)):
        h[j*n:(j+1)*n,i*n:(i+1)*n]=gate
    h=h+h.conj().T
    rotor=np.tile([p["rotor_constant_over_J"]*l*l for _,l in states],4)
    charge=np.tile([m+l for m,l in states],4)
    assert np.max(abs((charge[:,None]-charge[None,:])*h))<1e-14
    return h,rotor,[states.index((m,0)) for m in p["spin_states"]]


def form(z):
    return 3*(math.sin(z)-z*math.cos(z))/z**3


def run(cfg):
    p,ac=cfg["dimensionless"],cfg["acoustic"]
    h,r,ports=operators(cfg)
    e,g=np.linalg.eigh(h+np.diag(r))
    x=9*math.pi/2
    def step(t):
        return (g*np.exp(-1j*t*e))@g.conj().T[:,ports]
    right=[3*len(r)//4+i for i in ports]
    target=np.zeros((len(r),3),complex)
    target[right,np.arange(3)]=-1
    assert np.linalg.norm(step(x)-target)<1e-12
    modes=np.array([16/9,10/9])
    weights=np.array([15/16,21/25])
    delta=4*p["rotor_constant_over_J"]
    times=x*np.arange(97)/96
    worst=0.
    for t in times:
        states=step(t)
        energy=(abs(states)**2).T@r
        interaction=(states.conj().T@h@states).diagonal().real
        analytic=delta*float(weights@np.sin(modes*t)**2)/2
        worst=max(worst,abs(float(energy[1])-analytic))
        assert np.allclose(energy,[0,analytic,analytic],atol=2e-13)
        assert np.allclose(interaction,-energy,atol=2e-13)
    # For the periodic unperturbed source: omega in rad/s, J/h in cycles/s.
    freqs=2*modes*ac["J_over_h_Hz"]
    wave=2*math.pi*freqs/ac["v_m_s"]
    radius=ac["distance_m"]
    volume=np.array([form(k*ac["source_radius_m"])*form(k*ac["receiver_radius_m"]) for k in wave])
    harmonic=-(p["alpha_hop"]-p["gamma_rotor"])*delta*weights/4
    energy_scale=ac["h_J_s"]*ac["J_over_h_Hz"]
    clock=ac["clock_log_volume_slope"]*energy_scale*harmonic*wave**2*volume/(4*math.pi*ac["rho_kg_m3"]*ac["v_m_s"]**2*radius)
    raw=abs(clock[0]/clock[1])
    corrected=raw*volume[1]/volume[0]
    assert abs(corrected-20/7)<1e-12
    entangled=np.eye(3)/math.sqrt(3)
    overlap=np.vdot(target@entangled,step(x)@entangled)
    assert math.isclose(abs(overlap)**2,1,rel_tol=1e-12)
    return {"dimension_full":len(r),"joint_target_fidelity":round(abs(overlap)**2,13),
            "arrival_s":x/(2*math.pi*ac["J_over_h_Hz"]),
            "intermediate_energy_per_J_at_T_over_two":(delta*weights@np.sin(modes*x/2)**2/2).item(),
            "clock_sidebands_Hz":freqs.tolist(),"signed_clock_fractions_before_propagation_phase":clock.tolist(),
            "finite_ball_ratio":raw,"size_corrected_clock_ratio":corrected,
            "flight_time_s":radius/ac["v_m_s"]}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
