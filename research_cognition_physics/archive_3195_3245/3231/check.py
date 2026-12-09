"""Finite-energy source witnesses and a phase-reversed holdout on the round-3226 material."""
import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
OLD = runpy.run_path(str(HERE / CFG["source"]))
BRIDGE = OLD["B"]
PARAM = OLD["P"]
D = OLD["D"]


def diagonal_parts():
    material, bridge_cfg = BRIDGE["M"], BRIDGE["CFG"]
    routes = material["INP"]["background_preparations"]
    seed, _ = material["prepare"](routes[PARAM["background"]])
    baseline, _ = material["prepare"](routes[bridge_cfg["calibration_background"]])
    fixture = material["static"](baseline, material["RAIL"][0])[2]
    parts = []
    for state in BRIDGE["CONFIGS"]:
        bits = seed
        for choice, (left, right) in zip(state[:3], material["CTRL"]):
            if choice:
                bits ^= 1 << left
            if choice == 1:
                bits ^= 1 << right
        site = (material["RAIL"][state[3]] if state[3] < 3
                else bridge_cfg["mobile_rail_bridge_attachment"])
        q, _, force, _ = material["static"](bits, site)
        q2, _, force2, _ = material["static"](bits ^ material["MASK"], site)
        assert np.array_equal(q, q2) and np.array_equal(force, force2)
        aux = sum(c >= 2 for c in state[:3]) + int(state[3] >= 3)
        parts.append([BRIDGE["GAP"] * aux, 0.5 * q @ q, -force @ fixture])
    parts = np.array(parts).T
    assert np.allclose(parts.sum(axis=0) + 0.5 * fixture @ fixture,
                       BRIDGE["diagonals"](PARAM["background"]))
    return parts


class Port:
    def __init__(self, setting, diag):
        self.e, self.u, self.f = OLD["material"](setting)
        self.target = setting["target_index"]
        self.omega = self.e[self.target]
        self.x = PARAM["device_differential_position"]
        self.hop = BRIDGE["path_operators"](math.pi * setting["angle_over_pi"])[0]
        self.diag = diag
        self.levels, self.vectors = OLD["coupled"](self.e, self.f, self.omega, self.x)

    def energy(self, state):
        sh = state.reshape(2, D)
        material = self.u @ sh.T
        prob = np.sum(abs(material) ** 2, axis=1)
        hop_energy = np.vdot(material, self.hop @ material).real
        end_energy = -2 * self.x * np.vdot(sh[0], self.f @ sh[1]).real
        return np.r_[hop_energy, self.diag @ prob,
                     self.omega * np.sum(abs(sh[1]) ** 2), end_energy]

    def delta(self, state, time):
        task = self.vectors.T @ state
        final = self.vectors @ (np.exp(-1j * time * self.levels) * task)
        row = self.energy(final) - self.energy(state)
        assert abs(sum(row)) < 1e-10
        return row

    def phase_pair(self, i, time):
        pair = []
        for sign in (1, -1):
            state = np.zeros(2 * D, complex)
            state[i], state[D + i] = 1 / np.sqrt(2), 1j * sign / np.sqrt(2)
            pair.append(self.delta(state, time))
        return (pair[0] - pair[1]) / 2

    def edge(self, configs, time):
        i, j = [BRIDGE["INDEX"][tuple(s)] for s in configs]
        hop = self.hop[i, j]
        assert abs(hop) > 1
        grad = self.diag[:, j] - self.diag[:, i]
        rows = []
        for sign in (1, -1):
            initial = np.zeros(D, complex)
            initial[i], initial[j] = 1 / np.sqrt(2), 1j * sign / np.sqrt(2)
            final = self.u @ (np.exp(-1j * self.e * time) * (self.u.T @ initial))
            prob_change = abs(final) ** 2 - abs(initial) ** 2
            exchange = (np.vdot(final, self.hop @ final)
                        - np.vdot(initial, self.hop @ initial)).real
            rows.append(np.r_[exchange, self.diag @ prob_change, 0, 0])
        row = (rows[0] - rows[1]) / 2
        assert abs(sum(row)) < 1e-10
        return grad, row


def evaluate():
    diag = diagonal_parts()
    port = Port(PARAM[CFG["calibration_port"]], diag)
    gradients, rows = zip(*(port.edge(link, CFG["edge_wait"]) for link in CFG["microscopic_edges"]))
    prior = json.loads((HERE.parent / "3226/results.json").read_text(encoding="utf-8"))
    long_time = prior["calibration"]["specified_hold_time"]
    excited = np.eye(1, 2 * D, D).ravel()
    swap = port.delta(excited, long_time)
    assert np.isclose(swap[-1], prior["calibration"]["interaction_energy_final"], atol=1e-9)
    phase_time = CFG["probe_phase_time_fraction_of_half_period"] * math.pi / port.omega
    phase = port.phase_pair(0, phase_time)
    full = np.array([*rows, swap, phase])
    nodes, quadrature_weights = np.polynomial.legendre.leggauss(CFG["gauss_nodes"])
    def gated(sample, time):
        answer = np.zeros(6)
        for node, weight in zip(nodes, quadrature_weights):
            u = (node + 1) * CFG["detector_gate_width"] / 2
            answer += weight * (sample(time + u) - sample(u)) / 2
        return answer
    readouts = [gated(lambda t, edge=edge: port.edge(edge, t)[1], CFG["edge_wait"])
                for edge in CFG["microscopic_edges"]]
    readouts.append(gated(lambda t: port.delta(excited, t), long_time))
    readouts.append(gated(lambda t: port.phase_pair(0, t), phase_time))
    gated_full = np.array(readouts)
    # Probe scale is independently supplied. Each row measures the mean change
    # of a putative source during an autonomous interval, with sample means taken separately.
    independent_columns = [0, 1, 2, 3, 5]
    matrix = gated_full[:, independent_columns]
    inverse = np.linalg.inv(matrix)
    weights = np.linalg.solve(matrix, -gated_full[:, 4])
    assert max(abs(weights - 1)) < 1e-8
    bad_matter = -swap[4] / sum(swap[:4])
    wrong = np.array([bad_matter] * 4 + [1, 0])
    assert max(abs((full @ wrong)[:4])) < 1e-10
    error = CFG["absolute_error_per_signed_energy_difference"]
    bounds = error * np.sum(abs(inverse), axis=1)
    far = Port(PARAM[CFG["holdout_port"]], diag)
    order = 2 * CFG["gauss_nodes"]
    mass_width = max(np.ptp(port.levels), np.ptp(far.levels), np.ptp(port.e))
    component_norm_bound = max(np.linalg.norm(port.hop, ord=np.inf),
                               np.linalg.norm(far.hop, ord=np.inf), np.max(abs(diag)),
                               port.omega, far.omega, port.x * 0.8)
    quadrature_bound = (4 * component_norm_bound
                        * (mass_width * CFG["detector_gate_width"] / 2) ** order
                        / math.factorial(order))
    holdout = {}
    for time in CFG["holdout_times"]:
        signed = gated(lambda t: far.phase_pair(far.target, t), time)
        # Worst prediction uncertainty from calibration reading errors (matrix exact).
        error_bound = error * np.sum(abs(signed[independent_columns] @ inverse))
        holdout[str(time)] = dict(bare_components=signed, wrong_drift=float(signed @ wrong),
                                  weight_error_induced_bound=error_bound)
    facts = dict(edge_gradients=gradients, gradient_determinant=np.linalg.det(gradients),
                 probe_force_ground_site21=port.f[0, 0], phase_time=phase_time,
                 phase_derivative_probe=port.x * port.omega * port.f[0, 0],
                 signed_ledger_rows_before_gating=full, finite_gate_rows=gated_full,
                 singular_values=np.linalg.svd(matrix, compute_uv=False),
                 energy_bandwidth_bound=mass_width, component_norm_bound=component_norm_bound,
                 quadrature_abs_bound_times_1e15=quadrature_bound * 1e15,
                 fitted_weights=weights, common_wrong_matter_weight=bad_matter,
                 wrong_source_drifts=gated_full @ wrong, conservative_weight_error_bounds=bounds,
                 holdout_42_at_occupied_state=holdout, force42_occupied=far.f[far.target, far.target],
                 instantaneous_on_work_plusX_minusX_42=-2 * far.x * far.f[far.target, far.target])
    def rounded(x):
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [rounded(v) for v in x]
        return round(float(x), 10)
    return rounded(facts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "results.json"
    data = evaluate()
    if args.check:
        def agree(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(agree(a[k], b[k]) for k in a)
            return np.allclose(a, b, rtol=1e-7, atol=1e-8)
        assert agree(data, json.loads(path.read_text(encoding="utf-8")))
        print("3231 finite six-component witnesses OK")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
