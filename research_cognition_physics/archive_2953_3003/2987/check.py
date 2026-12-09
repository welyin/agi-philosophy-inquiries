"""Two physical four-site blocks, exact exchange transport and a local dark-port readout."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PI = math.pi


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def crossing_program():
    # Each B spin passes all four A spins, with one nearest-neighbour gate at a time.
    return [left for b in range(4) for left in range(b + 3, b - 1, -1)]


def transport(seam, alternate):
    labels = list(range(8))
    angles = [0.] * 8
    bridge_pairs = []
    outward = crossing_program()
    for left in outward:
        labels[left:left+2] = labels[left:left+2][::-1]
    assert labels == [4, 5, 6, 7, 0, 1, 2, 3]
    for left in reversed(outward):
        if left == 3:
            b, a = labels[left:left+2]
            bridge_pairs.append([a+1, b-3])
            if len(bridge_pairs) in alternate:
                angles[a] += seam
                angles[b] -= seam
        labels[left:left+2] = labels[left:left+2][::-1]
    assert labels == list(range(8))
    return angles, bridge_pairs


def check_partner(angles, seam, alternate):
    # All 256 spin configurations with two independent complex amplitudes for a reference qubit.
    rng = np.random.default_rng(2987)
    initial = rng.normal(size=(256,2)) + 1j*rng.normal(size=(256,2))
    initial /= np.linalg.norm(initial)
    indices = np.arange(256)
    bits = np.array([(indices >> (7-site)) & 1 for site in range(8)])
    out = initial.copy()
    outbound = crossing_program()
    count = 0
    for j, left in enumerate(outbound + outbound[::-1]):
        active = j >= len(outbound) and left == 3
        count += int(active)
        angle = seam if active and count in alternate else 0.
        changed = bits[left] ^ bits[left+1]
        destination = indices ^ ((changed * 3) << (6-left))
        factors = np.exp(1j*angle*(bits[left+1]-bits[left]))
        after = np.empty_like(out)
        after[destination] = factors[:,None]*out
        out = after
    target = np.exp(1j*(np.asarray(angles) @ bits))[:,None]*initial
    error = float(np.linalg.norm(out-target))
    assert error < 3e-14
    return error


def two_site_pulse(left, theta):
    v = np.zeros(4)
    v[left:left+2] = [1 / math.sqrt(2), -1 / math.sqrt(2)]
    return np.eye(4) + np.expm1(1j * theta) * np.outer(v, v)


def prepare_word():
    return (two_site_pulse(2, PI/2) @ two_site_pulse(0, PI/2)
            @ two_site_pulse(1, PI/2))


def pulse_cost(theta, onsite, hop_max, old):
    max_phase = PI * (1 - onsite / math.hypot(onsite, 4 * hop_max))
    n = math.ceil(theta / max_phase)
    gap = onsite / (1 - theta / (PI * n))
    hop = .25 * math.sqrt((gap - onsite) * (gap + onsite))
    tau = 2 * PI / gap
    assert hop <= hop_max + 1e-12
    assert abs((-np.exp(-.5j * onsite * tau))**n - np.exp(1j * theta)) < 1e-12
    delta_h = (4 * old["onsite_U_readout_error"] + 2 * old["hopping_readout_error"]
               + old["unwanted_hamiltonian_norm_during_pulse"])
    error = n * (tau * delta_h + (4*onsite + 2*hop_max + delta_h)
                 * old["clock_error_per_cycle"])
    return n, n*tau, error, (4*hop/gap)**2


def report():
    cfg = read("inputs.json")
    old = read(cfg["old_pulse_budget"])
    carrier = read(cfg["onsite_and_curvature"])
    ring = read(cfg["hopping_and_radius"])
    curvature, radius = carrier["chosen_holdout_K"], ring["reference_radius"]
    area = 2*PI*radius**2 / (1 + math.sqrt(1 - curvature*radius**2))
    gamma = curvature*area
    settings = [(0., []), (gamma, [1]), (-gamma, [1]), (gamma, [1, 2, 3, 4])]
    u = np.ones(4)/2
    axes = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])/2
    p = np.eye(4) - np.outer(u, u)
    w = prepare_word()
    init = np.eye(4)[:, 1]
    assert np.allclose(abs(w @ init), u)
    local_z = np.diag([1j, 1, 1j, -1])
    assert abs(np.vdot(u, local_z @ w @ init)) > 1-1e-13
    ge = math.sqrt(math.log(2 * cfg["old_family_size_reserved"] / old["family_failure_rate"])
                   / (2 * old["trials_per_setting"]))
    assert 2*cfg["simultaneous_observables"] <= cfg["old_family_size_reserved"]
    costs = [pulse_cost(t, carrier["finite_onsite_U"], ring["reference_hopping"], old)
             for t in [PI]*32 + [PI/2]*3 + [3*PI/2]*3]
    total_fault = old["integrated_error_during_idle_and_routing"] + sum(c[2] for c in costs)
    assert old["fixed_angle_per_compiled_gate"]
    trials = {}
    for name, (bearing, selected) in zip(cfg["settings"], settings):
        angles, pairs = transport(bearing, selected)
        d = np.diag(np.exp(1j*np.array(angles[:4])))
        partner_error = check_partner(angles, bearing, selected)
        s = np.linalg.svd(axes @ d @ axes.T, compute_uv=False)
        leakage = float(np.linalg.norm(u @ d @ p)**2)
        dark_probability = float(np.linalg.norm((w.conj().T @ d @ w @ init)[[0,2,3]])**2)
        assert abs(leakage-dark_probability) < 1e-13
        assert abs(np.linalg.norm(p @ d @ u)**2 - leakage) < 1e-13
        target = .75*math.sin(bearing/2)**2 if len(selected)==1 else 0.
        assert abs(target-leakage)<1e-13
        assert np.allclose(s, [1, 1, math.sqrt(1-target)])
        # On full two-spin SWAP the link acts on both active carriers. For fixed
        # z angles the exact gate-norm difference is 2|sin(delta_gamma/2)|.
        norm_error = total_fault + len(selected)*old["seam_angle_error"]
        intervals = {}
        for kind, error in [("site_dark", norm_error),
                            ("direct_spin2",norm_error+3*cfg["extra_z_error_per_site_per_layer"])]:
            amplitude = math.sqrt(leakage)
            bias = old["preparation_and_meter_bias"] + ge
            intervals[kind] = [max(0., max(0.,amplitude-error)**2-bias),
                               min(1., (amplitude+error)**2+bias)]
        trials[name] = dict(A_and_B_crossing_labels=pairs, A_return_angles=angles[:4],
                            B_return_angles=angles[4:], full_state_old_partner_residual=partner_error,
                            singular_values=list(map(float,s)), maximal_leak=leakage,
                            wrong_site_probability=dark_probability, state_norm_error=norm_error,
                            predicted_frequency_intervals=intervals)
    for kind in ("site_dark","direct_spin2"):
        for name in cfg["settings"][1:3]:
            assert trials[name]["predicted_frequency_intervals"][kind][0] > max(
                trials[k]["predicted_frequency_intervals"][kind][1] for k in (cfg["settings"][0],cfg["settings"][3]))
    return dict(seam_angle=gamma, common_radius=radius, copies_per_setting=old["trials_per_setting"],
                family_sampling_halfwidth=ge, return_neighbor_bonds=[i+1 for i in reversed(crossing_program())],
                total_finite_cycles=sum(c[0] for c in costs),active_time=sum(c[1] for c in costs),
                maximum_intermediate_double_occupancy=max(c[3] for c in costs),
                state_norm_error_without_seam=total_fault, settings=trials)


def agree(a,b):
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(agree(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(agree(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5e-11,abs_tol=1e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--write", action="store_true")
    args = parser.parse_args()
    answer = report()
    if not args.write:
        if not agree(answer,read("results.json")):
            raise SystemExit("Saved numbers differ")
        subprocess.run([sys.executable, "-B", str(HERE/"product_transport.py"), "--check"], check=True)
        print("2987 two-block routing, partner transport, compression and dark-port budgets verified.")
    else:
        (HERE/"results.json").write_text(json.dumps(answer,indent=2)+"\n",encoding="utf-8")
