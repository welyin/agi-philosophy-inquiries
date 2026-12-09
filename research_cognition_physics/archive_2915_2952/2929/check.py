"""Finite source-controlled links and a dynamical charge meter on three rows."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def spin_x(spin):
    labels = np.arange(-spin, spin)
    weights = np.sqrt((spin-labels)*(spin+labels+1))/2
    return np.diag(weights, 1) + np.diag(weights, -1)


X = np.diag(np.arange(-2, 3)/2)
D = np.kron(np.eye(3), X)
HX = spin_x(2)
HY = spin_x(1)


def hamiltonian(vertical, flux):
    phase = np.exp(2j*flux*np.diag(X))
    inner = phase[:,None]*HX*phase.conj()[None,:]
    h = (np.kron(np.eye(3),HX) + vertical*np.kron(HY,np.eye(5))).astype(complex)
    h[5:10,5:10] += inner-HX
    return h


def calculate_port(v, flux, coupling, exposure):
    h = hamiltonian(v,flux)
    levels, states = np.linalg.eigh(h)
    ground, final = states[:,0], states[:,2]
    gap = levels[2]-levels[0]
    dc = abs(np.vdot(final,D@ground))
    # The incident meter is excited. The terminal receipt is its ground state
    # together with the second even-transverse material level.
    joint = np.block([[h,coupling*D],[coupling*D,h+gap*np.eye(len(h))]])
    ev, vec = np.linalg.eigh(joint)
    start = np.r_[0*ground,ground]
    stop = np.r_[final,0*final]
    capacity = (stop.conj()@vec)*(vec.conj().T@start)
    p = abs(capacity@np.exp(-1j*(ev-ev[0])*exposure))**2
    isolation = min(np.diff(levels)[[0,1,2]])
    # Absolute readouts also checked in the opposite spin sector.
    return {"gap":float(gap),"dipole_magnitude":float(dc),
            "joint_ticket_probability":float(p),"minimum_adjacent_target_gap":float(isolation)}


def run(inp):
    branches = []
    flux = inp["oriented_loop_phase"]
    for v in inp["vertical_frequencies"]:
        coeff = v/(1-4*v*v)
        # For a centre-minus-outer edge phase Phi, |d/dPhi <f|D|g>|=v/(1-4v^2).
        a = calculate_port(v,flux,inp["meter_coupling"],inp["exposure"])
        b = calculate_port(v,-flux,inp["meter_coupling"],inp["exposure"])
        null = calculate_port(v,0,inp["meter_coupling"],inp["exposure"])
        assert null["joint_ticket_probability"] < 1e-18
        assert a["minimum_adjacent_target_gap"] > .19
        assert all(abs(a[k]-b[k])<1e-10 for k in a)
        eps = 1e-6
        small = calculate_port(v,eps,inp["meter_coupling"],2)
        assert abs(small["dipole_magnitude"]/eps-coeff)<1e-7
        branches.append({"vertical_frequency":v,"absolute_linear_dipole_slope":coeff,
                         "signal":a,"uniform_control":null})
    # Two signs on a fixed menu (curled and uniform). A single signed spin is enough.
    k = 2*len(branches)
    samples = math.sqrt(math.log(2*k/inp["family_failure_budget"])/(2*inp["per_setting_all_launches"]))
    free = 2*inp["independent_one_loop_phase_error"]
    joint_error = 3*free + inp["fixed_aggregate_free_plus_meter_operator_error"]
    hw = (samples + 2*inp["initial_and_final_trace_or_effect_errors_each"]
          + 2*inp["exposure"]*joint_error + 2*3.2*inp["clock_error"])
    assert all(row["signal"]["joint_ticket_probability"]>2*hw for row in branches)
    return {"branches":branches,"joint_ticket_halfwidth":hw,"sampling_halfwidth":samples}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():
            compare(v,b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):
            compare(v,w)
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=2e-10),(a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    out = HERE/"results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        compare(result,json.loads(out.read_bytes()))
        print("2929: static response and independent energy-meter ticket checked.")
