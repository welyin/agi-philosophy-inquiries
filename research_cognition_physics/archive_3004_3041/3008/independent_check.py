"""Independently test lower-branch loading, which-path loss and two-clock phases."""
import argparse
import json
from math import asin, hypot, pi
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
ACTIVE=np.array([1.,0.])


def levels(x, det, coupling=4.0):
    return np.linalg.eigh(np.array([[x,coupling],[coupling,det]],dtype=float))


def evolve_active(x, det, time):
    energies, states=levels(x,det)
    return states@(np.exp(-1j*time*energies)*(states.T@ACTIVE))


def ramp_bound(x, det, duration):
    start=10.
    g=4.
    slope=det-start
    location=np.clip(-(start-x)*slope/(slope**2+4*g*g),0.,1.)
    mingap=hypot(start-x+location*slope,2*g*location)
    return (2+pi/2)*g*(start-x)/(duration*mingap**3)


def evaluate(det):
    positions=np.array([0.,.875,1.,1.5,1.875])
    duration=2000.
    time=4.
    rng=np.random.default_rng(9030)
    lower=np.array([levels(x,det)[0][0] for x in positions])
    weights=np.array([abs(levels(x,det)[1][0,0])**2 for x in positions])
    bare_outputs=np.array([evolve_active(x,det,time) for x in positions])
    overlaps=bare_outputs@bare_outputs.conj().T
    delta=lower[-1]-lower[2]-lower[1]+lower[0]
    phase=abs(delta)*time
    eta=max(ramp_bound(x,det,duration) for x in positions)
    # Conditional Ramsey with the other label held fixed. Each return arc is
    # the actual schedule played backwards; no time-reversed Schrodinger clock.
    pairs=[(0,2),(1,4)]
    ratios=[overlaps[x,y]*np.exp(-1j*(lower[y]-lower[x])*time) for x,y in pairs]
    # Partner carries the energy label. Its marginal alone cannot see lost coherence.
    pop=np.array([.25,.25,.25,0.,.25])
    ideal=np.exp(-1j*time*lower)
    fidelity=np.einsum("i,ij,j->",pop*ideal.conj(),overlaps,pop*ideal).real
    independent_ref=np.linalg.norm((pop*ideal.conj())@bare_outputs)**2
    np.testing.assert_allclose(fidelity,independent_ref)
    # Test the worst second-order interference bound on generic reciprocal ramps
    # with arbitrary dynamical phases (including very large preparation phases).
    worst=0.
    for _ in range(32):
        states=[]
        decay_phases=[]
        for x in positions:
            b=rng.uniform(0,eta)*np.exp(1j*rng.uniform(0,2*pi))
            a=np.sqrt(1-abs(b)**2)*np.exp(1j*rng.uniform(0,2*pi))
            matrix=np.array([[a,-b.conjugate()],[b,a.conjugate()]])
            energies=levels(x,det)[0]
            output=matrix.T@(np.exp(-1j*energies*time)*(matrix@ACTIVE))
            states.append(output)
            decay_phases.append((a/abs(a))**2*np.exp(-1j*energies[0]*time))
        coh=np.array(states)@np.array(states).conj().T
        expected=np.outer(decay_phases,np.conj(decay_phases))
        worst=max(worst,float(np.max(abs(coh-expected))))
    assert worst <= 8*eta*eta+1e-14
    return {"levels_x":positions.tolist(),"squared_lower_projection_of_bare_active":weights.tolist(),
            "bare_ramsey_abs_for_A_with_B0_then_B1":[float(abs(z)) for z in ratios],
            "bare_ramsey_phase_error_rad_for_A_with_B0_then_B1":[float(np.angle(z)) for z in ratios],
            "bare_test_purified_fidelity_against_lower_evolution":float(fidelity),
            "conditional_energy":float(delta),"conditional_phase_increment_t4_rad":float(phase),
            "lower_encoded_concurrence_t4":float(np.sin(phase/2)),
            "complementary_concurrence_wait":float(pi/abs(delta)),
            "ramp_duration_per_leg":duration,"rigorous_excited_amplitude_each_way":float(eta),
            "rigorous_coherence_error_unconditional":float(8*eta**2),
            "rigorous_four_Ramsey_phases_error_rad":float(4*asin(8*eta**2)),
            "max_unloaded_joint_state_norm_error":float(2*eta+2*eta**2)}


def verify(found,saved):
    if isinstance(found,dict):
        assert found.keys()==saved.keys()
        for key in found:
            verify(found[key],saved[key])
    else:
        np.testing.assert_allclose(found,saved,rtol=2e-11,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    arg=parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--write",action="store_true")
    arg.add_argument("--check",action="store_true")
    mode=parser.parse_args()
    data={str(det):evaluate(det) for det in (-3,3)}
    output=HERE/"independent_results.json"
    if mode.write:
        with output.open("w",encoding="utf-8") as stream:
            json.dump(data,stream,indent=2,allow_nan=False)
            stream.write("\n")
    else:
        verify(data,json.loads(output.read_text(encoding="utf-8")))
        print("3008 independent: bare routing, retained partner, finite ramps and clock plaquette verified")
