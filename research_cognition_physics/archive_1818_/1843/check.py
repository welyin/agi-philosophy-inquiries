"""Transport the released pairs and complete support in a constrained Bianchi I cell."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
GAP = 2 * np.sqrt(2)


def emission():
    contact = runpy.run_path(str(HERE / CFG["contact"]))
    release = runpy.run_path(str(HERE / CFG["release"]))
    reference, prepared, old, h, time, _, _ = contact["prep"]()
    gate = np.kron(release["converter"](), np.eye(7)) @ old["unitary"](h, 2 * time)
    boundary = np.diag([.25, .25, .1, .1, .1, .1, .1])
    readings = json.loads((HERE / CFG["prior_readings"]).read_bytes())["rows"]
    weights = {}
    for phase in (-1, 0, 1):
        joint = gate @ np.kron(reference + phase * (prepared - reference), boundary) @ gate.conj().T
        field = np.trace(joint.reshape(3, 7, 3, 7), axis1=1, axis2=3)
        pair = np.r_[field.diagonal()[1:].real, 0.]
        np.testing.assert_allclose(pair.sum(), 4/9, atol=1e-14, rtol=0)
        old_angle = readings[f"t2_lambda{phase}"]["two_oblique_difference_over_gap"]
        assert abs((pair[0] - pair[1])/6 - old_angle) < 6e-11
        weights[phase] = pair
    return weights


def material(log_scale, pairs, dust):
    inverse = np.exp(-2 * log_scale)
    volume = np.exp(log_scale.sum())
    energy = np.sqrt(1 + inverse)
    density = (dust + 2 * pairs @ energy/GAP)/volume
    pressure = 2 * pairs * inverse / (GAP * energy * volume)
    return density, pressure


def beam(pairs, dust, n, length, steps, coupling, vacuum_lambda=0.):
    initial_density, _ = material(np.zeros(3), pairs, dust)
    h0 = np.sqrt((coupling * initial_density + vacuum_lambda)/3)
    y = np.r_[np.zeros(3), np.full(3, h0), np.zeros(9), 0.]
    max_constraint = 0.

    def rhs(state):
        log_scale, h = state[:3], state[3:6]
        density, pressure = material(log_scale, pairs, dust)
        inverse = np.exp(-2 * log_scale)
        raised = inverse * n
        frequency = np.sqrt(n @ raised)
        curvature = coupling * (pressure + .5 * (density - pressure.sum()))
        h_dot = curvature + vacuum_lambda - h.sum()*h
        angular = np.diag(inverse) - np.outer(raised, raised) / frequency**2
        return np.r_[frequency*h, frequency*h_dot, angular.ravel(), frequency]

    ds = length / steps
    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs(y + ds*k1/2)
        k3 = rhs(y + ds*k2/2)
        k4 = rhs(y + ds*k3)
        y += ds * (k1 + 2*k2 + 2*k3 + k4)/6
        h = y[3:6]
        density, _ = material(y[:3], pairs, dust)
        max_constraint = max(max_constraint, abs(h @ np.roll(h, 1) - coupling*density - vacuum_lambda))
    moment = y[6:15].reshape(3, 3)
    first = np.cross(n, [0., 0., 1.])
    first /= np.linalg.norm(first)
    frame = np.stack([first, np.cross(n, first)], axis=1)
    screen = np.exp(y[:3])[:, None] * (moment @ frame)
    assert np.linalg.norm((np.exp(-y[:3])*n) @ screen) < 1e-12
    distance = np.sqrt(np.linalg.norm(np.cross(screen[:, 0], screen[:, 1])))
    return distance, max_constraint


def run():
    weights = emission()
    gross = CFG["rest_budget_in_gaps"]
    coupling = CFG["coupling_8piG_gap_over_initial_volume"]
    dirs = np.array(CFG["directions"], dtype=float)
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    assert CFG["cosmological_constant"] == 0
    for n in dirs:
        for vacuum_lambda in (0., .21):
            value, residual = beam(np.zeros(3), 0., n, 1., 128, 0., vacuum_lambda)
            assert abs(value-1.) < 6e-12 and residual < 1e-13
    rows = {}
    for phase, outgoing in weights.items():
        for setting in CFG["support_cases"]:
            moving = {"rest": np.zeros(3), "parallel": outgoing,
                      "interchanged": outgoing[[1, 0, 2]]}[setting]
            pairs = outgoing + moving
            dust = gross - moving.sum()
            rho, pressure = material(np.zeros(3), pairs, dust)
            np.testing.assert_allclose(rho, gross + 4/9, atol=1e-14, rtol=0)
            delta = (dirs[0]**2 - dirs[1]**2) @ pressure
            data = {"initial_density": round(float(rho), 10),
                    "initial_pressure_trace": round(float(pressure.sum()), 10),
                    "initial_null_stress_difference": round(float(delta), 10),
                    "distance_cubic_coefficient": round(float(-coupling*delta/12), 12)}
            for length in CFG["affine_windows"]:
                estimates, residuals = [], []
                for steps in CFG["grids"]:
                    readings = [beam(pairs, dust, n, length, steps, coupling) for n in dirs]
                    estimates.append(np.array([r[0] for r in readings]))
                    residuals.append(max(r[1] for r in readings))
                fine = estimates[-1]
                difference = fine[0] - fine[1]
                if abs(delta) < 1e-13:
                    assert abs(difference) < 1e-13
                else:
                    assert delta*difference < 0
                assert max(abs(fine-estimates[-2])) < 5e-10
                assert residuals[-1] < 5e-10
                data[str(length)] = {"angular_distances": np.round(fine, 10).tolist(),
                                     "difference": round(float(difference), 10),
                                     "last_grid_shift": round(float(max(abs(fine-estimates[-2]))), 13),
                                     "constraint_residual": round(float(residuals[-1]), 13)}
            rows[f"{phase} {setting}"] = data
    for phase in (-1, 1):
        aligned = rows[f"{phase} parallel"]
        swapped = rows[f"{phase} interchanged"]
        assert aligned["initial_pressure_trace"] == swapped["initial_pressure_trace"]
        assert abs(aligned["1.0"]["difference"]) > 4*CFG["distance_resolution_per_ray"]
        for setting in CFG["support_cases"]:
            assert rows[f"{phase} {setting}"]["1.0"]["difference"] == -rows[f"{-phase} {setting}"]["1.0"]["difference"]
    return {"rows": rows, "vacuum_affine_distance_tests": ["Minkowski", "de Sitter"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = run()
    path = HERE / "results.json"
    if args.check:
        assert output == json.loads(path.read_bytes())
        print("1843 PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
