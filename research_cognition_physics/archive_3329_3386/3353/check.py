"""Autonomous trit and four fixed-number fermions, resolved in exact spin blocks."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
OMEGA = np.exp(2j*np.pi/3)
SHIFT = np.diag([1, OMEGA, OMEGA**2])


def spins(spin):
    m = np.arange(-spin, spin+1)
    raising = np.diag(np.sqrt((spin-m[:-1])*(spin+m[:-1]+1)), -1)
    # Double the conventional angular momentum: one particle has Pauli eigenvalues.
    return [raising+raising.T, (raising-raising.T)/1j, 2*np.diag(m)]


def contacts(cfg, wiring):
    if wiring == "position":
        base = np.ones((3, 3))/3
    else:
        base = np.eye(3)/3
        base[0, 1] = base[1, 0] = cfg["positive_port_01"]
        base[1, 2] = base[2, 1] = cfg["positive_port_12"]
        if wiring == "defect":
            base[0, 2] = base[2, 0] = cfg["forbidden_port_defect"]
        if wiring in ("reversed", "mirror"):
            base = base[np.ix_([0, 2, 1], [0, 2, 1])]
    result = [np.linalg.matrix_power(SHIFT, j) @ base @ np.linalg.matrix_power(SHIFT, -j)
              for j in range(3)]
    np.testing.assert_allclose(sum(result), np.eye(3), atol=1e-14)
    assert np.min(np.linalg.eigvalsh(base)) >= -1e-12
    return result


def parts(cfg, wiring, gap, spin):
    axes = spins(spin)
    clock = np.kron(np.diag([0, gap, gap]), np.eye(2*spin+1))
    sign = -1 if wiring == "mirror" else 1
    coupling = -sign*cfg["controller_coupling"]*sum(np.kron(b, j) for b, j in zip(contacts(cfg,wiring), axes))
    return clock, coupling, np.kron(np.eye(3), axes[2])


def readouts(cfg, state):
    state = state.reshape(3, 5)
    counts = np.sum(np.abs(state)**2, axis=0)
    mobile = np.array(list(product((0, 1), repeat=4)))
    sizes = mobile.sum(axis=1)
    probabilities = np.array([counts[k]/math.comb(4, k) for k in sizes])
    angle = np.pi*cfg["source_angle_over_pi"]
    q0 = mobile @ (np.array([1., -1., 0., 0.])/math.sqrt(2))
    stiffness = probabilities @ q0**2
    root_p = np.array([1, 1, -1, -1])/2
    root_q = np.array([0, 0, 1, -1])/math.sqrt(2)
    blind_p = np.array([0, 1, -1, 0])/math.sqrt(2)
    blind_q = np.array([1, 1, 1, -3])/math.sqrt(12)

    def relative_curvatures(source, p, q):
        weighted = probabilities*np.cos(angle*(mobile @ source)/4)
        return [float(weighted @ (mobile @ probe)**2 / stiffness) for probe in [p,q]]

    root = relative_curvatures(cfg["root"], root_p, root_q)
    held = relative_curvatures(cfg["holdout"], blind_p, blind_q)
    phase = angle*(mobile @ cfg["holdout"])
    loop = probabilities @ np.exp(1j*phase)
    clock_density = state @ state.conj().T
    return {
        "mobile_count_probabilities_0_through_4": counts.tolist(),
        "one_color_mobile_probability": np.arange(5) @ counts / 4,
        "even_weight_A_minus_4B": (counts[1]+counts[3])/4 - 4*counts[2]/6,
        "clock_return_probability": clock_density[0, 0].real,
        "clock_purity": np.trace(clock_density @ clock_density).real,
        "root_curvatures_over_own_zero": root,
        "root_P_minus_Q": root[0]-root[1],
        "heldout_P_minus_Q": held[0]-held[1],
        "zero_field_stiffness": cfg["hopping"]*stiffness/8,
        "energy_above_zero_at_heldout": 2*cfg["hopping"]*(1-probabilities @ np.cos(phase/4)),
        "loop_real": loop.real,
        "loop_imag": loop.imag,
    }


def stationary(cfg, wiring, gap):
    levels = []
    multiplicities = [20, 15, 1]
    for spin in range(3):
        clock, coupling, _ = parts(cfg, wiring, gap, spin)
        energies, eigenvectors = np.linalg.eigh(clock+coupling)
        levels.extend(np.repeat(energies, multiplicities[spin]))
        if spin == 2:
            ground = eigenvectors[:, 0]
            sector_low = energies[0]
    ordered = sorted(levels)
    assert len(ordered) == 210 and abs(sector_low-ordered[0]) < 1e-10
    out = readouts(cfg, ground)
    out.update(energy=float(ordered[0]), full_fixed_number_gap=float(ordered[1]-ordered[0]))
    b20 = contacts(cfg,wiring)[0][2,0]
    out["early_clock_escape_from_north_product_over_time_squared"] = float(24*cfg["controller_coupling"]**2*abs(b20)**2)
    excited_clock = gap*(1-out["clock_return_probability"])
    out["sudden_release_work_removing_coupling_only"] = excited_clock-ordered[0]
    # Permutation symmetry of axes in the nondegenerate S=2 ground fixes this marginal.
    np.testing.assert_allclose(np.dot(out["mobile_count_probabilities_0_through_4"],np.arange(-2,3)**2),2)
    np.testing.assert_allclose(out["zero_field_stiffness"],cfg["hopping"]/48)
    theta = np.pi*cfg["source_angle_over_pi"]
    root_split = -3*(1-np.cos(theta/4))*out["even_weight_A_minus_4B"]
    np.testing.assert_allclose(out["root_P_minus_Q"],root_split,atol=1e-12)
    return out, ground


def finite_loading(cfg, wiring, elapsed, ground):
    gap = cfg["clock_gap"]
    clock, load, z_axis = parts(cfg, wiring, gap, 2)
    count = cfg["loading_steps"]
    state = np.zeros(15, complex)
    state[4] = 1
    for j in range(1, count+1):
        u = j/count
        s = u*u*(3-2*u)
        matrix = clock + s*load - (1-s)*cfg["initial_z_bias"]*z_axis
        energy, basis = np.linalg.eigh(matrix)
        state = basis @ (np.exp(-1j*energy*elapsed/count)*(basis.conj().T @ state))
    assert abs(np.vdot(state,state)-1) < 5e-12
    residual = ((clock+load) @ state)
    return {
        "duration": elapsed,
        "probability_final_ground": abs(np.vdot(ground,state))**2,
        "net_work_including_all_switches": np.vdot(state,residual).real+4*cfg["initial_z_bias"],
        "excess_over_final_ground": np.vdot(state,residual).real-np.vdot(ground,(clock+load) @ ground).real,
        "readouts": readouts(cfg,state),
    }


def compute(cfg):
    axes = spins(2)
    direction = sum(axes)/math.sqrt(3)
    L = sum(OMEGA**j*op for j,op in enumerate(axes))
    np.testing.assert_allclose(direction @ L - L @ direction, 2*L, atol=2e-14)
    tilted = np.linalg.eigh(direction)[1][:, -1]
    dark = np.kron([1., 0., 0.], tilted)
    clock, interaction, _ = parts(cfg, "selected", cfg["clock_gap"], 2)
    predicted = -4*cfg["controller_coupling"]/math.sqrt(3)
    assert np.linalg.norm((clock+interaction) @ dark-predicted*dark) < 2e-13
    out = {}
    ground = {}
    for wiring in ["position", "selected", "reversed", "mirror", "defect"]:
        out[wiring], ground[wiring] = stationary(cfg, wiring, cfg["clock_gap"])
    assert abs(out["selected"]["root_P_minus_Q"]) < 1e-12
    assert abs(out["selected"]["heldout_P_minus_Q"]+0.0001230684830613) < 1e-12
    assert abs(out["selected"]["loop_imag"]+out["mirror"]["loop_imag"]) < 1e-12
    scan = []
    for gap in cfg["clock_gap_scan"]:
        pos, _ = stationary(cfg, "position", gap)
        scan.append({"gap":gap, "root_split":pos["root_P_minus_Q"], "loop_imag":pos["loop_imag"],
                     "clock_return_probability":pos["clock_return_probability"]})
    # A common lower bound along the entire interpolating family for these parameters.
    g = cfg["controller_coupling"]
    assert abs(g-3)<1e-14 and abs(cfg["initial_z_bias"]-3)<1e-14
    minimum_axis = math.sqrt(3)
    lower = np.linalg.eigvalsh([[2*minimum_axis, -4*g],
                               [-4*g, cfg["clock_gap"]-4*g+4*minimum_axis]])[0]
    assert lower > 0
    return {
        "full_four_fermion_trit_space_dimension": 210,
        "gap_lower_bound_entire_loading_path": lower,
        "stationary": out,
        "ordinary_gap_scan": scan,
        "selected_finite_loading": [finite_loading(cfg,"selected",t,ground["selected"])
                                    for t in cfg["loading_times"]],
    }


def compare(first, second):
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            compare(first[key], second[key])
    elif isinstance(first, list):
        assert len(first) == len(second)
        for p, q in zip(first, second):
            compare(p,q)
    else:
        assert math.isclose(first, second, abs_tol=3e-10, rel_tol=2e-9), (first,second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))
    value = compute(cfg)
    path = BASE/"results.json"
    if args.check:
        compare(value,json.loads(path.read_text(encoding="utf-8")))
        print("3353 trit selection, 210-state gap and finite loading verified")
    else:
        path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
