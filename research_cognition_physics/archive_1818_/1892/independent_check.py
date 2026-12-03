"""Finite resonant clock references, momentum bins and a real colour partner."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LENGTH = 128
D = 3


def assert_close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-11)


def physical_pulse(matrix, k, phase):
    # |0,n> and |1,n-k> are exactly degenerate. Other endpoint states stay put.
    result = matrix.copy()
    a, b = matrix[0, k:], matrix[1, :-k]
    result[0, k:] = (a + np.exp(-1j*phase)*b)/math.sqrt(2)
    result[1, :-k] = (np.exp(1j*phase)*a-b)/math.sqrt(2)
    return result


def batteries(k):
    size = LENGTH+4
    reference = np.zeros(size, complex)
    reference[2:2+LENGTH] = 1/math.sqrt(LENGTH)
    prepared = physical_pulse(np.stack([reference, 0*reference]), k, 0)
    charge = np.stack([np.arange(size), np.arange(size)+k])
    assert_close(np.sum(charge*np.abs(prepared)**2), np.vdot(reference, charge[0]*reference))
    state = prepared@prepared.conj().T
    effects = []
    for angle in [0, math.pi/2]:
        rows = [physical_pulse(np.stack(v), k, angle)[0] for v in
                ([reference, 0*reference], [0*reference, reference])]
        effect = np.stack(rows).conj()@np.stack(rows).T
        effects.append(effect)
        assert_close(np.diag(effect), [.5, .5])
    a = 1-k/LENGTH
    assert_close(state, np.array([[1,a],[a,1]])/2)
    return state, effects, a**2


def colour_environment(name):
    omega = np.eye(D).reshape(-1)/math.sqrt(D)
    low = np.outer(omega, [1,0]).astype(complex)
    if name == "free":
        high = low.copy()
    elif name == "recoil_mark":
        high = np.outer(omega, [1/3, math.sqrt(8)/3])
    elif name == "colour":
        u = np.diag([1,1j,-1j])
        high = np.outer((u/np.sqrt(D)).reshape(-1), [1,0])
    elif name == "colour_dependent_recoil":
        high = np.zeros_like(low)
        high[0] = [1,0]
        high[4] = [0,1j]
        high[8] = [-.6,.8]
        high /= np.sqrt(D)
    else:
        raise ValueError(name)
    assert_close(np.vdot(high, high), 1)
    projection = omega.conj()@high
    f = np.vdot(projection, projection).real
    z = np.vdot(low, high)
    assert_close(abs(projection[1])**2, f-abs(z)**2)
    return f, z


def measured(reference, effects, relative):
    rho = reference.copy()
    rho[1,0] *= relative
    rho[0,1] = rho[1,0].conjugate()
    rates = [np.trace(e@rho).real for e in effects]
    return (2*rates[0]-1) + 1j*(2*rates[1]-1)


def decompose(weights, amps, fidelities):
    w = np.array(weights)
    z = np.array(amps)
    f = np.array(fidelities)
    mean = w@z
    terms = np.array([w@(1-f), w@(f-np.abs(z)**2), w@np.abs(z-mean)**2])
    assert min(terms) > -1e-12
    assert_close(terms.sum(), 1-abs(mean)**2)
    return terms.tolist()


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (complex,np.complexfloating)):
        return clean([obj.real, obj.imag])
    y = round(float(obj),11)
    return 0. if y == 0 else y


def run():
    old = json.loads((HERE/"../1888/independent_results.json").read_text(encoding="utf8"))
    receipt = next(r["either_nonzero_heat"] for r in old["material_trials"]
                   if r["theta_over_pi"] == .25 and r["model"] == "whole_carrier")
    old_box = json.loads((HERE/"../1882/results.json").read_text(encoding="utf8"))
    gap = old_box["equation_of_state"]["gap"]
    momenta = [0., math.sqrt(5289)/4]
    low, high = np.hypot(10.,momenta), np.hypot(11.,momenta)
    freqs = high-low
    assert_close(freqs, [1.,.5])
    assert_close([low[1], high[1]], [83/4,85/4])
    banks = [batteries(k) for k in [2,1]]
    rows = {}
    for label in ["free","recoil_mark","colour","colour_dependent_recoil"]:
        f,z = colour_environment(label)
        rows[label]={}
        for multiple in [0,1,2,4]:
            angles = np.exp(-1j*multiple*math.pi*freqs)
            actual = [measured(st, read, angle*z) for (st,read,_),angle in zip(banks,angles)]
            calibrated = [value/entry[2] for value,entry in zip(actual,banks)]
            assert_close(calibrated, angles*z)
            loss = decompose([.5,.5], calibrated,[f,f])
            rows[label][str(multiple)]={
                "raw_clock_complex": sum(actual)/2, "kinematically_calibrated_bins": calibrated,
                "three_losses_at_calibrated_reference":loss,
                "singlet_given_high":f, "high_and_singlet_per_admitted":f/2}
        assert_close(rows[label]["0"]["singlet_given_high"], f)
    for key in rows["colour"]:
        assert_close(rows["colour"][key]["raw_clock_complex"],rows["recoil_mark"][key]["raw_clock_complex"])
    assert_close([rows[t]["0"]["singlet_given_high"] for t in ("free","recoil_mark","colour")],[1,1,1/9])
    assert_close(rows["free"]["2"]["three_losses_at_calibrated_reference"], [0,0,1])
    assert_close(rows["free"]["4"]["three_losses_at_calibrated_reference"], [0,0,0])
    return clean({"actual_rest_gap_original_units":gap,"clock_source_ready":receipt,
                  "pc_over_gap":momenta,"kinetic_gaps_over_rest_gap":freqs.tolist(),
                  "velocities_over_c_in_fast_bin":[momenta[1]/low[1],momenta[1]/high[1]],
                  "reference_visibilities": [b[2] for b in banks],
                  "time_in_original_hbar_per_energy_unit":[n*math.pi/gap for n in [2,4]],
                  "limited_sample_high_and_singlet_per_original_recoil_vs_colour":
                       [receipt/2,receipt/18],
                  "examples_pi_in_time_units":rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify = parser.parse_args().check
    result = run()
    path = HERE/"independent_results.json"
    if verify:
        if json.loads(path.read_text(encoding="utf8")) != result:
            raise SystemExit("1892 independent numerical record mismatch")
        print("1892 independent",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
