"""Two coaxial quantum rotors, with laboratory Peierls coupling for each mass."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


ROOT = Path(__file__).resolve().parent


def expectation(state, observable):
    return float(np.vdot(state, observable @ state).real)


def run():
    data = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    radius = data["outer_radius"]
    inner = data["inner_radius"]
    masses = np.array(data["masses"])
    inertia_r = data["support_inertia"]
    pin = data["pin_cos_two_angle"]
    pulse = data["pulse_B"]
    limit = data["odd_p_cutoff"]
    p = np.arange(-limit, limit + 1, 2)
    up = np.diag(np.ones(len(p) - 1), -1)
    cos2 = (up + up.T) / 2
    sin2 = (up - up.T) / (2j)
    start = np.asarray(p == data["initial_payload_p"], dtype=complex)
    kinetic_powers = [p, p**2]
    times = np.array(data["time_in_units_pi_over_pin"]) * math.pi / pin

    def geometry(q, rho):
        radii2 = np.array([inner**2, inner**2, rho**2])
        return float(masses @ radii2), float(q @ radii2) / 2

    def matrix(q, rho, ell, field):
        inertia, gamma = geometry(q, rho)
        return np.diag((p - gamma * field)**2 / (2 * inertia)
                       + (ell - p)**2 / (2 * inertia_r)) + pin * cos2

    def ramp(state, eig, basis, gamma, inertia, field, count):
        duration = data["ramp_duration"]
        step = duration / count
        free_step = (basis * np.exp(-1j * eig * step)) @ basis.T
        out = state.copy()
        for j in range(count):
            b = field * (1 - math.cos(math.pi * (j + .5) / count)) / 2
            v = (-gamma * b * p + (gamma * b)**2 / 2) / inertia
            half = np.exp(-.5j * step * v)
            out = half * (free_step @ (half * out))
        return out

    rows = {}
    spectra = {}
    for label, q_list in data["charges"].items():
        q = np.array(q_list)
        inertia, gamma = geometry(q, radius)
        h0 = matrix(q, radius, 0, 0)
        eig, basis = np.linalg.eigh(h0)
        initial_coeff = basis.T @ start
        rows[label] = []

        def force(field):
            mech = p - gamma * field
            return (masses[-1] * radius * mech**2 / inertia**2
                    + q[-1] * radius * field * mech / inertia)

        for time in times:
            state = basis @ (np.exp(-1j * eig * time) * initial_coeff)
            prob = abs(state)**2
            p1, p2 = (float(prob @ power) for power in kinetic_powers)
            pin_energy = pin * expectation(state, cos2)
            energy = expectation(state, h0)
            work = [expectation(state, matrix(q, radius, 0, b)) - energy
                    for b in [-pulse, pulse]]
            force_split = float(prob @ (force(pulse) - force(-pulse))) / (2 * pulse)
            mu = gamma * p1 / inertia
            assert abs((work[0] - work[1]) / (2 * pulse) - mu) < 2e-12
            dr = 2e-5
            numeric_force = -(expectation(state, matrix(q, radius + dr, 0, pulse))
                              - expectation(state, matrix(q, radius - dr, 0, pulse))) / (2 * dr)
            assert abs(numeric_force - prob @ force(pulse)) < 2e-9
            assert abs(energy - (p2 / inertia + p2 / inertia_r) / 2 - pin_energy) < 2e-12
            assert abs(energy - (1 / inertia + 1 / inertia_r) / 2) < 2e-12
            row = {"time": float(time), "p_minus_one_probability": float(prob[p == -1][0]),
                   "payload_L": p1, "support_L": -p1, "support_impulse": 1-p1,
                   "support_torque": -2 * pin * expectation(state, sin2),
                   "p_squared": p2, "pin_energy": pin_energy, "total_energy": energy,
                   "moment": mu, "force_at_zero": float(prob @ force(0)),
                   "odd_force_per_B": force_split, "sudden_work_minus_plus": work}
            if time == times[-1]:
                ramp_data = []
                for count in data["ramp_steps"]:
                    signed_work, forces, support_after = [], [], []
                    for b in [-pulse, pulse]:
                        final = ramp(state, eig, basis, gamma, inertia, b, count)
                        signed_work.append(expectation(final, matrix(q, radius, 0, b)) - energy)
                        forces.append(float(abs(final)**2 @ force(b)))
                        support_after.append(-float(abs(final)**2 @ p))
                    ramp_data.append({"steps": count, "work_minus_plus": signed_work,
                                      "work_odd_moment": (signed_work[0] - signed_work[1]) / (2*pulse),
                                      "force_odd_per_B": (forces[1] - forces[0]) / (2*pulse),
                                      "support_L_minus_plus": support_after})
                assert abs(ramp_data[-1]["force_odd_per_B"]-ramp_data[-2]["force_odd_per_B"]) < 3e-7
                row["finite_ramp"] = ramp_data
            rows[label].append(row)

        spec = []
        for ell in data["joint_spectrum_total_L"]:
            for b in [-pulse, 0., pulse]:
                h = matrix(q, radius, ell, b)
                e, u = np.linalg.eigh(h)
                residuals = []
                for j in (0, 1):
                    inside = h @ u[:, j] - e[j] * u[:, j]
                    seam = (pin / 2) * u[[0, -1], j]
                    residuals.append(float(np.linalg.norm(np.concatenate([inside, seam]))))
                assert max(residuals) < 1e-11
                assert min(e[2]-e[1], e[1]-e[0]) > .1 and e[1] < .4
                spec.append({"ell": ell, "B": b, "first_odd_gap": float(e[1]-e[0]),
                             "sin2_line_strength": float(abs(np.vdot(u[:, 1], sin2 @ u[:, 0]))**2),
                             "relative_twist": (inertia * ell + inertia_r * gamma * b)/(inertia + inertia_r)})
        spectra[label] = spec

    expected_distance = (limit+2-abs(data["initial_payload_p"]))//2
    z = pin * (times[-1] + data["ramp_duration"])
    def tail(moment):
        term = z**expected_distance / math.factorial(expected_distance)
        subtotal = 0.
        for n in range(expected_distance, expected_distance + 100):
            subtotal += term * (1 + 2*n)**moment
            term *= z / (n+1)
        return float(2 * subtotal * (1 + 1e-14))
    for ia, ib in zip(rows["A"], rows["B"]):
        assert abs(ia["payload_L"] - ib["payload_L"]) < 2e-13
        assert abs(ia["moment"] + 2 * ib["moment"]) < 2e-13
    return {"source": "Conditional nonrelativistic rotor model; predicted magnetic and mechanical readouts",
            "calibrations": {"payload_inertia": inertia, "support_inertia": inertia_r,
                             "single_winding_rotation_phase": 2*math.pi*inertia*data["external_rotation_for_interferometer"],
                             "magnetic_winding_phases_A_B": [2*math.pi*geometry(np.array(q), radius)[1]*pulse
                                                            for q in data["charges"].values()]},
            "dynamics": rows, "spectra": spectra,
            "bounds": {"first_missing_step": expected_distance, "interaction_argument": float(z),
                       "state_norm_tail": tail(0), "p_weighted_state_norm_tail": tail(1)}}


def same(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            same(actual[key], expected[key])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            same(a, b)
    elif isinstance(actual, (float, int)):
        assert math.isclose(actual, expected, abs_tol=3e-10, rel_tol=2e-9), (actual, expected)
    else:
        assert actual == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    computed = run()
    dest = ROOT / "results.json"
    if args.check:
        same(computed, json.loads(dest.read_text(encoding="utf-8")))
        print("3515 verified: two free rotors, signed field work and radial reaction")
    else:
        dest.write_text(json.dumps(computed, indent=2, allow_nan=False) + "\n", encoding="utf-8")
