"""Resolved spin transfers, paid counting interferometer and continuous nine-state delivery."""
import argparse
import hashlib
import json
from math import pi
from pathlib import Path
from typing import NamedTuple

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


class Material(NamedTuple):
    a: int
    b: int
    twice_spin: int
    bank: int


def charge(v):
    return 2*(v.a+v.b)+v.twice_spin


def budget(v):
    return v.a**2+v.b**2+v.bank


def flip(v, stop):
    a = v.a + (v.twice_spin if stop=="A" else 0)
    b = v.b + (v.twice_spin if stop=="B" else 0)
    nxt = Material(a,b,-v.twice_spin,budget(v)-a**2-b**2)
    assert 0 <= nxt.bank <= INPUT["power_bank_initial_and_cap"][1]
    assert charge(v)==charge(nxt) and budget(v)==budget(nxt)
    return nxt


def traversal(v, order):
    states=[v]
    for stop in order:
        nxt=flip(states[-1],stop)
        assert flip(nxt,stop)==states[-1]
        states.append(nxt)
    return states


def clean(x):
    return round(float(x),10) or 0.0


def phasor(z):
    return [clean(z.real),clean(z.imag)]


def physical_counting_phase(v, alpha):
    # Evolve with added A stiffness, make one A+,B- transfer using a ready spin,
    # accrue the rest of the phase and reverse the transfer including its bank.
    actuator_spin=1
    probe=Material(v.a,v.b,actuator_spin,v.bank)
    shifted=traversal(probe,"AB")[-1]
    assert traversal(shifted,"BA")[-1]==probe
    u=alpha/2
    phase=np.exp(-1j*(2*pi-u)*v.a**2-1j*u*shifted.a**2)
    assert abs(phase-np.exp(-1j*u*(2*v.a+1)))<1e-12
    return phase


def interferometry(start, order):
    end=traversal(start,order)[-1]
    q=end.a-start.a
    def expected(alpha):
        return (physical_counting_phase(start,alpha).conjugate()
                *physical_counting_phase(end,alpha))
    grid=INPUT["characteristic_grid"]
    angles=2*pi*np.arange(grid)/grid
    chi=np.array([expected(x) for x in angles])
    qs=np.arange(-2,3)
    reconstructed=np.exp(1j*np.outer(qs,angles))@chi/grid
    assert np.allclose(reconstructed,(qs==q).astype(int))
    if order=="ABAB":
        assert np.allclose(chi,np.exp(-7j*angles))  # five-angle alias outside declared instrument
    extra=pi*INPUT["heldout_alpha_over_pi"]
    assert abs(expected(extra)-sum(reconstructed*np.exp(-1j*qs*extra)))<1e-12
    return {"q_order_minus_two_through_two":[clean(x.real) for x in reconstructed],
            "two_nonzero_training_phasors":[phasor(z) for z in chi[1:3]],
            "heldout_complex_phasor":phasor(expected(extra))}


def continuous(start, physical_B, cut_contact=False):
    stages=traversal(start,INPUT["contact_order"])
    matter=[start]*5+stages[1:]
    assert len(matter)==9
    ba,bb=physical_B
    bare=np.array([ba*v.a**2+bb*v.b**2+v.bank for v in matter],dtype=float)
    vshift=bare-bare[0]
    hops=np.array(INPUT["local_hopping_magnitudes_in_g"],dtype=float)
    if cut_contact:
        hops[5]=0
    kinetic_hop=np.diag(hops,1)+np.diag(hops,-1)
    h=kinetic_hop+np.diag(vshift)
    w,basis=np.linalg.eigh(h)
    x=pi*INPUT["registered_time_over_pi_hbar_per_g"]
    evolution=(basis*np.exp(-1j*x*w))@basis.T
    answers=[]
    for source in INPUT["known_source_routes"]:
        psi=evolution[:,source]
        p=abs(psi)**2
        mean_a=sum(prob*(v.a-start.a) for prob,v in zip(p,matter))
        mean_b=sum(prob*(v.b-start.b) for prob,v in zip(p,matter))
        spin_change=sum(prob*(v.twice_spin-start.twice_spin)/2 for prob,v in zip(p,matter))
        assert abs(mean_a+mean_b+spin_change)<1e-12
        decouple=float(vshift@p)
        assert abs(decouple+np.vdot(psi,kinetic_hop@psi).real)<1e-12
        answers.append({"all_source_completion":clean(p[-1]),"old_far_edge":clean(sum(p[4:])),
                        "A_and_B_and_spin_mean_angular_changes":[clean(t) for t in (mean_a,mean_b,spin_change)],
                        "sudden_off_work_in_g":clean(decouple)})
    return {"stage_bare_offsets_in_g":[clean(t) for t in vshift],"two_sources":answers}


def run():
    paid=json.loads((HERE/INPUT["paid_routes"]).read_text(encoding="utf-8"))
    assert paid["links"]==13 and paid["linkwise_combined_energy_exact"]
    assert len(INPUT["local_hopping_magnitudes_in_g"])==8
    a,b=INPUT["initial_rotors_in_hbar"]
    v=Material(a,b,1,INPUT["power_bank_initial_and_cap"][0])
    poses=traversal(v,INPUT["contact_order"])
    assert poses[-1]==Material(1,-1,1,20)
    calibrated=continuous(v,INPUT["calibration_rotor_B_over_g"])
    heldout=continuous(v,INPUT["heldout_rotor_B_over_g"])
    rival=continuous(v,INPUT["heldout_rotor_B_over_g"],True)
    assert all(r["all_source_completion"]==0 for r in rival["two_sources"])
    # For a permitted incoherent mixture the same Fourier inversion retains all five probabilities.
    qs=np.arange(-2,3)
    p=np.array([0.01,0.12,0.11,0.24,0.52])
    angles=2*pi*np.arange(5)/5
    chi=np.exp(-1j*np.outer(angles,qs))@p
    assert np.allclose(np.exp(1j*np.outer(qs,angles))@chi/5,p)
    return {"resolved_mA_mB_twiceS_and_actual_bank":[list(t) for t in poses],
            "calibration":{"ABAB":interferometry(v,"ABAB"),"AABB":interferometry(v,"AABB")},
            "one_bank_suffices_for_counting_and_all_five_stages":True,
            "matched_inertia":calibrated,"unfitted_inertia_change":heldout,
            "coefficient_changed_with_inertia_rival":rival}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    output=HERE/"results.json"
    raw=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    if parser.parse_args().check:
        if output.read_bytes()!=raw:
            raise ValueError("ordered material gate, impulse calibration or held-out result changed")
    else:
        output.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
