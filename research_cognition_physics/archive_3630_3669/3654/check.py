"""Copper echo holdouts and balanced elastic versus TT source projectors."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def constants(speeds):
    longitudinal, soft, hard = [speeds[k]**2 for k in ("L", "T_slow", "T_fast")]
    a44 = hard
    a11 = longitudinal + soft - hard
    a12 = a11 - 2*soft
    assert a44 > 0 and a11 > a12 and a11 + 2*a12 > 0
    return a11, a12, a44


def christoffel(unit, a):
    a11, a12, a44 = a
    return (a44*np.eye(3) + (a12+a44)*unit[..., :, None]*unit[..., None, :]
            + (a11-a12-2*a44)*unit[..., :, None]**2*np.eye(3))


def holdouts(speeds, held):
    a = constants(speeds)
    output = {}
    for name, direction in (("100", [1., 0., 0.]), ("111", [1., 1., 1.])):
        n = np.array(direction) / np.linalg.norm(direction)
        v = np.sqrt(np.linalg.eigvalsh(christoffel(n, a)))
        assert abs(v[1]-v[0]) < 1e-10
        output[name] = {}
        for label, pred in (("T", v[0]), ("L", v[2])):
            measured = held[name][label+"_m_s"]
            output[name][label] = {"prediction_m_s": float(pred), "observed_m_s": measured,
                                    "relative_discrepancy_percent": 100*float(pred/measured-1)}
    return output


def residues(n, weights, elastic):
    _, pol = np.linalg.eigh(christoffel(n, elastic))
    qlong = pol[..., :, -1]
    ex, ey, ez = np.eye(3)
    pairs = [np.outer(ez, ex) + np.outer(ex, ez), np.outer(ex, ex) - np.outer(ey, ey)]
    projector = np.eye(3) - n[:, :, None]*n[:, None, :]
    out = {}
    for key, moment in zip(("zx_plus_xz", "xx_minus_yy"), pairs):
        f = n @ moment.T
        shear = f - np.sum(f*qlong, axis=1)[:, None]*qlong
        planar = projector @ moment @ projector
        tt = planar - 0.5*np.trace(planar, axis1=1, axis2=2)[:, None, None]*projector
        out[key] = {"elastic_two_shear": float(weights @ np.sum(shear**2, axis=1)),
                    "TT": float(0.5*weights @ np.sum(tt**2, axis=(1, 2)))}
    return out


def cone(half_angle, elastic, order):
    if half_angle == 0:
        return residues(np.array([[0., 0., 1.]]), np.array([1.]), elastic)
    low = math.cos(math.radians(half_angle))
    x, w = np.polynomial.legendre.leggauss(order)
    z = low + (1-low)*(x+1)/2
    az = 2*np.pi*np.arange(4*order)/(4*order)
    sine = np.sqrt(1-z*z)[:, None]
    n = np.stack([sine*np.cos(az), sine*np.sin(az), z[:, None]*np.ones(len(az))], axis=2)
    weights = np.repeat(w/(2*len(az)), len(az))
    return residues(n.reshape(-1, 3), weights, elastic)


def calculate(settings):
    training = settings["training_one_110_cut"]
    speeds = training["speed_m_s"]
    other = settings["holdout_other_cuts"]
    protocol = settings["protocol"]
    times = training["echo_us"]
    raw = {k: 2000*training["thickness_mm_as_printed"]/np.mean(t) for k, t in times.items()}
    data = {"fitted_C_over_density_m2_s2": list(constants(speeds)),
            "other_cuts_from_printed_velocities": holdouts(speeds, other),
            "training_speeds_reconstructed_from_echoes": raw,
            "other_cuts_from_displayed_thickness_and_times": holdouts(raw, other),
            "shear_echo_ratio_110": times["T_slow"][0]/times["T_fast"][0],
            "shear_echo_separation_us": times["T_slow"][0]-times["T_fast"][0],
            "echo_separation_in_transducer_periods":
                (times["T_slow"][0]-times["T_fast"][0])*settings["source"]["shear_transducer_MHz"],
            "source_residues_by_cone_degrees": {},
            "rotated_analyzer_normalized_powers": {}}
    for angle in protocol["angular_acceptance_deg"]:
        coarse = cone(angle, constants(speeds), 12)
        fine = cone(angle, constants(speeds), 24)
        for source, responses in coarse.items():
            assert all(abs(v-fine[source][k]) < 2e-10 for k, v in responses.items())
        data["source_residues_by_cone_degrees"][str(angle)] = fine
    for degree in protocol["rotation_angles_deg"]:
        angle = math.radians(degree)
        data["rotated_analyzer_normalized_powers"][str(degree)] = {
            "vector": math.cos(angle)**2, "TT": math.cos(2*angle)**2}
    arm = protocol["example_force_pair_spacing_over_shear_wavelength"]
    data["central_acoustic_bright_moment_finite_arm_power_factor"] = float(np.sinc(arm/math.sqrt(2))**2)
    return data


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(same(v, w) for v, w in zip(a, b))
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=4e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    out = HERE/"results.json"
    if args.check:
        assert same(data, json.loads(out.read_text(encoding="utf-8")))
        print("3654 OK")
    else:
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
