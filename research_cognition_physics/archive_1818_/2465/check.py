"""Track opposite real charge increments against an independent area readout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run(cfg):
    r0, q0 = cfg["initial_radius"], cfg["initial_charge"]
    mass0 = (r0**2 + q0**2) / (2 * r0)
    b, step = cfg["charge_per_delivered_energy"], cfg["delivered_energy"]
    density = cfg["entropy_density"]
    alpha = cfg["internal_log_volume_coefficient"]
    gaps = np.array(cfg["thermometer_gaps"])[:, None]
    nodes, weights = np.polynomial.legendre.leggauss(cfg["quadrature_order"])
    times, weights_t = (nodes + 1) * step / 2, weights * step / 2
    rows = []
    for sign in (-1, 1):
        mass = mass0 + times
        charge = q0 + sign * b * times
        radius = mass + np.sqrt(mass**2 - charge**2)
        slope = (1 - charge**2 / radius**2) / (2 * radius)
        # Two paid equilibrium probes; balance is a separate input in the positive fixture.
        odds = np.exp(-gaps / (slope / (2 * np.pi)))
        t1, t2 = -gaps / np.log(odds)
        np.testing.assert_allclose(t1, t2, rtol=2e-14)
        potential = charge / radius
        mass1, q1 = mass0 + step, q0 + sign * b * step
        radius1 = mass1 + np.sqrt(mass1**2 - q1**2)
        geom_entropy = density * 4 * np.pi * (radius1**2 - r0**2)
        test = {}
        for name, coefficient in (("area", 0.0), ("charge_dependent_volume", alpha)):
            phi = potential + 2 * coefficient * charge * t1
            thermal = np.dot(weights_t, (1 - sign * b * phi) / t1)
            expected = -coefficient * (q1**2 - q0**2)
            np.testing.assert_allclose(thermal - geom_entropy, expected, atol=3e-14)
            work = sign * b * np.dot(weights_t, phi)
            test[name] = {
                "work": float(work), "heat": float(step - work),
                "thermal_entropy_increment": float(thermal),
                "residual_against_area": float(thermal - geom_entropy),
            }
        rows.append({"delivered_charge_sign": sign, "stored_partner_charge": -sign * b * step,
                     "end_radius": float(radius1), "area_entropy_increment": float(geom_entropy),
                     "receipts": test})

    # One outer clock sends an ingoing pulse, then receives the reflected outgoing pulse.
    inner, outer = cfg["echo_mirror_and_clock_radii"]
    rp = inner + (outer - inner) * (1 + nodes) / 2
    def outgoing(r):
        return (1 - 2 * mass0 / r + q0**2 / r**2) / 2
    v0 = outgoing(rp)
    shape = (4 * (rp - inner) * (outer - rp) / (outer - inner)**2) ** 4
    v1 = v0 * (1 + cfg["external_echo_amplitude"] * shape * v0)
    proper_unit = np.sqrt(2 * outgoing(outer)) * (outer - inner) / 2
    echoes = [float(proper_unit * np.dot(weights, 1 / v)) for v in (v0, v1)]
    assert echoes[1] < echoes[0]
    left, right = [row["receipts"]["charge_dependent_volume"]["residual_against_area"]
                   for row in rows]
    return {"initial_mass": mass0, "branches": rows, "unlabelled_residual": (left + right) / 2,
            "signed_residual": (right - left) / 2, "outer_clock_echo_times": echoes}


def rounded(item):
    if isinstance(item, dict):
        return {key: rounded(value) for key, value in item.items()}
    if isinstance(item, list):
        return [rounded(value) for value in item]
    if isinstance(item, float):
        return float(format(item, ".12g")) if abs(item) > 1e-13 else 0.0
    return item


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    replay = cli.parse_args().check
    answer = rounded(run(json.loads((HERE / "inputs.json").read_bytes())))
    encoded = (json.dumps(answer, ensure_ascii=False, indent=2) + "\n").encode()
    target = HERE / "results.json"
    if replay:
        if json.loads(target.read_bytes()) != answer:
            raise SystemExit("Saved charge or geometry receipt differs.")
    else:
        target.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])
