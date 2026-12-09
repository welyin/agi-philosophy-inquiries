"""Eight-coordinate audit of the two-state cartridge, with integer record statistics."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close_tree(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            close_tree(actual[key], expected[key])
    elif isinstance(actual, str):
        assert actual == expected
    else:
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-20)


class Frame:
    # Nodes counterclockwise from lower left. Last two links are the diagonals.
    ends = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]])
    signs = np.array([0, 0, 0, 0, 1, -1])

    def __init__(self, baseline, heat):
        self.mass = baseline["node_mass_kg"]
        a = baseline["side_m"]
        self.r0 = (a / 2) * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        self.inc = np.zeros((6, 4))
        self.inc[np.arange(6), self.ends[:, 0]] = -1
        self.inc[np.arange(6), self.ends[:, 1]] = 1
        delta = self.inc @ self.r0
        self.l0 = np.linalg.norm(delta, axis=1)
        normals = delta / self.l0[:, None]
        b = (self.inc[:, :, None] * normals[:, None, :]).reshape(6, 8)
        data = baseline["calibration"]
        k = self.mass * data["rectangle_rad_s"] ** 2 / 2
        h = self.mass * data["breathing_rad_s"] ** 2 / 2 - k
        self.stiff = np.array([k, k, k, k, h, h])
        bare = b.T @ (self.stiff[:, None] * b)
        x, self.d = (b[0] + b[2]) / 2, self.signs @ b
        inverse = np.linalg.pinv(bare, rcond=1e-10)
        # Rank-one compliance update for the differential measuring spring.
        self.kappa = 1 / (heat["observed_work_ratio"] * (x @ inverse @ x)) - 1 / (self.d @ inverse @ self.d)
        self.hess = bare + self.kappa * np.outer(self.d, self.d)
        self.ascending = b[4]

    def linear(self, force, time):
        eig, vec = np.linalg.eigh(self.hess / self.mass)
        physical = eig > 1e-8
        vec, eig = vec[:, physical], eig[physical]
        assert len(eig) == 5
        response = (1 - np.cos(np.sqrt(eig) * time)) / eig
        return float((self.d @ vec) @ (response * (vec.T @ self.ascending)) * force / self.mass)

    def integrate(self, force, time, steps):
        src = np.zeros(6)
        src[4] = force
        dt = time / steps

        def geometry(position):
            vectors = self.inc @ position
            lengths = np.linalg.norm(vectors, axis=1)
            strains = lengths - self.l0
            d = strains @ self.signs
            tension = self.stiff * strains + self.kappa * d * self.signs - src
            acceleration = -self.inc.T @ ((tension / lengths)[:, None] * vectors) / self.mass
            return strains, d, acceleration

        pos = self.r0.copy()
        vel = np.zeros_like(pos)
        _, _, acc = geometry(pos)
        for _ in range(steps):
            vel += dt * acc / 2
            pos += dt * vel
            strains, d, acc = geometry(pos)
            vel += dt * acc / 2
        energy = (self.mass * np.sum(vel**2) + self.stiff @ strains**2 + self.kappa * d**2) / 2
        out = force * strains[4]
        assert abs(energy - out) < 1e-12
        assert np.linalg.norm(vel.sum(axis=0)) < 1e-12
        return float(d), float(energy), float(out)


def audit():
    frozen = read(HERE / "inputs.json")
    data = read(HERE / frozen["frame"])
    heat = read(HERE / frozen["thermal"])
    frame = Frame(data, heat)
    time = data["holdout"]["clock_s"]
    spec = frozen["spectrum"]
    n, gap = spec["excited_count"], spec["gap_at_zero_J"]
    force_per_site = -spec["gap_difference_high_minus_low_J"] / spec["calibration_span_m"]
    force_halfwidth = spec["absolute_halfwidth_difference_J"] / spec["calibration_span_m"]
    assert frozen["partner"]["P_B1"] == .5
    assert n * gap < frozen["energy"]["energy_store_J"]
    threshold = data["holdout"]["decision_threshold_m"]
    branches = {}
    for eta in frozen["candidates"].values():
        theta = np.deg2rad(frozen["fixture"]["diagonal_setting_deg"])
        factor = 1 - eta * np.sin(2 * theta)**2
        force = n * force_per_site * factor
        tangent = frame.linear(force, time)
        rough, _, _ = frame.integrate(force, time, 768)
        finite, energy, out = frame.integrate(force, time, 1536)
        dark, _, _ = frame.integrate(0, time, 2)
        assert dark == 0
        assert abs(rough - finite) < 1e-10
        joint = np.diag([.5, 0., 0., .5])  # |B,n/N> basis, unconditioned
        bit = np.kron(np.diag([0., 1.]), np.eye(2))
        shift = np.kron(np.eye(2), np.diag([dark, finite]))
        mean = np.trace(joint @ shift)
        cov = np.trace(joint @ bit @ shift) - mean * np.trace(joint @ bit)
        assert np.isclose(cov, finite / 4)
        # Run the full inverse at each corner. For the endpoints, the positive
        # diagonal response decreases with its squared frequency and increases
        # with time up to half a period; see the analytic range in the review.
        corners = []
        cal = data["calibration"]
        for wr, wb, r, pulse, slope in itertools.product((-1, 1), repeat=5):
            mod = {"node_mass_kg": data["node_mass_kg"], "side_m": data["side_m"],
                   "calibration": dict(cal)}
            mod["calibration"]["rectangle_rad_s"] += wr * cal["shared_frequency_halfwidth_rad_s"]
            mod["calibration"]["breathing_rad_s"] += wb * cal["shared_frequency_halfwidth_rad_s"]
            heat_ratio = heat["observed_work_ratio"] + r * heat["ratio_halfwidth"]
            trial = Frame(mod, {"observed_work_ratio": heat_ratio})
            stop = time + pulse * data["holdout"]["clock_halfwidth_s"]
            corners.append(trial.linear(n * (force_per_site + slope * force_halfwidth) * factor, stop))
        # 0.0811 um covers old maximal 0.303 mN force and the same parameter box.
        margin_um = (1e6 * data["holdout"]["differential_ruler_halfwidth_m"]
                     + frozen["fixture"]["unmodelled_hardware_allowance_um"] + .0811)
        uncoupled = np.eye(4) / 4
        cov_independent = np.trace(uncoupled @ bit @ shift) - np.trace(uncoupled @ shift) * .5
        assert cov_independent == 0
        branches[str(float(eta))] = {
            "force_N": force,
            "linear_um": tangent * 1e6,
            "finite_um": finite * 1e6,
            "integrator_halving_um": abs(finite - rough) * 1e6,
            "all_starts_cov_B_D_um": float(cov * 1e6),
            "all_starts_prob_B1_and_trigger": .5 * int(finite >= threshold),
            "scrambled_partner_cov_B_D_um": float(cov_independent * 1e6),
            "scrambled_partner_prob_B1_and_trigger": .25 * int(finite >= threshold),
            "bounded_occupied_reading_um": [min(corners) * 1e6 - margin_um, max(corners) * 1e6 + margin_um],
            "mechanical_energy_nJ_at_read": energy * 1e9,
            "source_work_nJ_at_read": out * 1e9,
        }
    assert branches["0.0"]["finite_um"] > 60 > branches["0.5"]["finite_um"]
    return {
        "kappa_determined_from_full_compliances_N_m": frame.kappa,
        "occupied_gap_resource_J": n * gap,
        "single_occupied_site_tangent_response_m": frame.linear(force_per_site, time),
        "nominal_population_at_feedback_line_linear": threshold / frame.linear(force_per_site, time),
        "branches": branches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    result = audit()
    path = HERE / "independent_results.json"
    if options.check:
        close_tree(result, read(path))
        print("3671 independent eight-coordinate check passed")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
