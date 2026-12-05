"""Finite Gauss/bank ring and one flying charge with a programmed neutral spin."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EYE = np.eye(2)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def pair(value):
    return [round(float(value.real), 10) + 0., round(float(value.imag), 10) + 0.]


def axis_projector(axis):
    return (EYE + np.tensordot(axis, PAULI, axes=1)) / 2


def finite_ring(bound, price, reserve, hops, onsite):
    ns = list(range(-bound, bound + 1))
    states = [(n, 0) for n in ns] + [(n, i) for n in ns[:-1] for i in (1, 2)]
    index = {s: i for i, s in enumerate(states)}
    h = np.zeros((2 * len(states), 2 * len(states)), complex)
    for i, (n, site) in enumerate(states):
        flux = [n + int(k < site) for k in range(3)]
        assert all(flux[(v-1) % 3] - flux[v] == int(v == site) - int(v == 0) for v in range(3))
        assert all(reserve - price*f*f >= 0 for f in flux)
        site_slice = slice(2*i, 2*i+2)
        h[site_slice, site_slice] = onsite[site]
        dest = (n + int(site == 2), (site + 1) % 3)
        if dest in index:
            j = index[dest]
            right = slice(2*j, 2*j+2)
            h[right, site_slice] = hops[site] * EYE
            h[site_slice, right] = hops[site].conjugate() * EYE
    return h, index, 2 * len(ns)


def evaluate(cfg, src, ring, axes, complementary, phase=0):
    occupied = np.array(ring["site_costs"])
    complement = np.array(complementary)
    hops = np.array(ring["forward_edge_strengths"]) * np.exp(1j*np.array(ring["forward_edge_phases"]))
    hops[2] *= np.exp(1j*phase)
    charge_loop = np.prod(hops)
    projectors = [axis_projector(axis) for axis in axes]
    onsite = [a*p + b*(EYE-p) for a, b, p in zip(occupied, complement, projectors)]
    price = src["electric_energy_unit"]
    reserve = src["reserve_energy_per_link"]
    bound = math.isqrt(reserve // price)
    h, idx, home = finite_ring(bound, price, reserve, hops, onsite)
    home_spin = np.linalg.eigh(projectors[0])[1][:, -1]
    vectors = []
    for n in cfg["adjacent_home_circulations"]:
        v = np.zeros(len(h), complex)
        i = idx[n, 0]
        v[2*i:2*i+2] = home_spin
        vectors.append(v)
    start, end = vectors
    assert np.isclose(np.vdot(start, end), 0.)
    eig, ev = np.linalg.eigh(h)
    prefix = []
    for alpha in (0., math.pi/2, math.pi, 3*math.pi/2):
        psi = (start + np.exp(1j*alpha)*end) / math.sqrt(2.)
        weights = abs(ev.conj().T @ psi)**2
        assert np.isclose(sum(weights), 1.)
        prefix.append(weights)
    weights = np.array(prefix)
    moments = {}
    for k in (3, 5):
        raw = weights @ eig**k
        recovered = (raw[0]-raw[2]+1j*(raw[1]-raw[3]))/2
        exact = np.vdot(end, np.linalg.matrix_power(h, k) @ start)
        assert abs(recovered-exact) < 2e-9
        moments[k] = exact
    assert abs(moments[3] - charge_loop) < 1e-12
    u = (occupied-complement)/2
    chi = np.dot(axes[0], np.cross(axes[1], axes[2]))
    ratio = moments[5]/moments[3]
    assert np.isclose(ratio.imag, -u[1]*u[2]*chi, atol=1e-9)
    e = cfg["schur_energy_in_units"]
    hb = h[home:, home:]
    g = np.linalg.eigvalsh(hb).min()
    schur = h[:home, :home] + h[:home, home:] @ np.linalg.solve(e*np.eye(len(hb))-hb, h[home:, :home])
    assert e < g
    kappa = np.vdot(end[:home], schur @ start[:home])
    zb, zc = e*EYE-onsite[1], e*EYE-onsite[2]
    small = zb@zc - abs(hops[1])**2*EYE
    den = np.linalg.det(small)
    assert abs(den.imag)<1e-10 and den.real>0
    calc = charge_loop*np.vdot(home_spin, np.linalg.solve(small, home_spin))
    assert abs(kappa-calc)<1e-12
    assert np.isclose((kappa/charge_loop).imag, ratio.imag/den.real, atol=1e-12)
    # Independent complete home-band spectroscopy: assemble the resolvent by polarization.
    assert e < eig.min()
    amplitudes = ev[:home, :].conjugate().T
    def read_state(psi):
        return float(abs(amplitudes @ psi)**2 @ (1/(e-eig)))
    basis = np.eye(home)
    measured = np.diag([read_state(state) for state in basis]).astype(complex)
    for i in range(home):
        for j in range(i+1,home):
            p = [read_state((basis[i]+np.exp(1j*a)*basis[j])/math.sqrt(2))
                 for a in (0.,math.pi/2,math.pi,3*math.pi/2)]
            measured[j,i] = (p[0]-p[2]+1j*(p[1]-p[3]))/2
            measured[i,j] = measured[j,i].conjugate()
    recovered = e*np.eye(home)-np.linalg.inv(measured)
    assert np.linalg.norm(recovered-schur,ord=2)<2e-12
    ramsey = {}
    for t in cfg["ramsey_times_in_hbar_over_unit"]:
        amplitudes = weights @ np.exp(-1j*t*eig)
        ramsey[str(t)] = np.round((1+amplitudes.imag)/2,10).tolist()
    return {"energy_range": np.round([min(eig),max(eig)],8).tolist(),
            "eliminated_gap": round(float(g),8), "moments_3_5":[pair(moments[3]),pair(moments[5])],
            "fifth_over_third": pair(ratio), "eliminated_determinant":round(float(den.real),8),
            "schur_loop":pair(kappa),"schur_loop_phase_rad":round(float(np.angle(kappa)),10),
            "ramsey_bright_per_ready_trial_for_four_preparations":ramsey}


def run():
    cfg = load("inputs.json")
    src, ring, ref = (load(cfg[key]) for key in ("source","ring","references"))
    axes = np.array([ref["calibrated_neutral_reference_bloch_vectors"][i] for i in "ABC"],dtype=float)
    costs = cfg["orthogonal_line_site_energies"]
    plus = evaluate(cfg, src, ring, axes, costs)
    mirrored = evaluate(cfg, src, ring, axes*np.array([1.,-1.,1.]), costs)
    flat = evaluate(cfg, src, ring, axes, [costs[0],ring["site_costs"][1],costs[2]])
    twisted = evaluate(cfg, src, ring, axes, costs, .37)
    assert np.isclose(plus["fifth_over_third"][1],-mirrored["fifth_over_third"][1])
    assert np.isclose(plus["fifth_over_third"][1],twisted["fifth_over_third"][1])
    assert np.isclose(flat["fifth_over_third"][1],0)
    assert np.isclose(plus["schur_loop_phase_rad"],-mirrored["schur_loop_phase_rad"])
    assert plus["energy_range"]==mirrored["energy_range"]
    eps3, eps5 = cfg["calibration_budget_abs_complex_moments"]
    c3=abs(complex(*plus["moments_3_5"][0]))
    ratio=abs(complex(*plus["fifth_over_third"]))
    err=(eps5+ratio*eps3)/(c3-eps3)
    # Uniform repeated-interaction implementation with static H0 and one program per site and step.
    bare=np.array(ring["forward_edge_strengths"])
    max_h=max(costs) + max(bare+np.roll(bare,1)) + max(abs(np.array(ring["site_costs"])-costs))
    t=cfg["heldout_time"]
    rounds=cfg["exchange_program_rounds"]
    prob_err=2*(max_h*t)**2/rounds
    probs=[case["ramsey_bright_per_ready_trial_for_four_preparations"][str(t)][1]
           for case in (plus,mirrored)]
    trials=cfg["example_independent_ready_trials_per_configuration"]
    sampling=math.sqrt(math.log(4/.01)/(2*trials))
    assert abs(probs[0]-probs[1]) > 2*(prob_err+sampling)
    return {"orthogonal_references":plus,"mirror_references":mirrored,
            "one_unsplit_virtual_site":flat,"additional_bare_loop_phase_point37":twisted,
            "absolute_complex_ratio_error_bound":round(float(err),8),
            "per_preparation_probability_error_for_program_refresh":round(float(prob_err),10),
            "program_triples_per_heldout_run":rounds,
            "two_configuration_99pct_simultaneous_sampling_radius":round(sampling,8)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=run()
    path=HERE/"results.json"
    if p.parse_args().check:
        assert load("results.json")==result,"Stored results differ"
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("1922 main",hashlib.sha256(path.read_bytes()).hexdigest()[:12])

