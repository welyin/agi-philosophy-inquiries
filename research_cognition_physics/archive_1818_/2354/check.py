"""Material recoil and distinguishable electric-dipole emissions. Run with --check to verify."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def directions():
    z, weights = np.polynomial.legendre.leggauss(6)
    phi = 2 * np.pi * np.arange(12) / 12
    radial = np.sqrt(1 - z[:, None] ** 2)
    xyz = np.stack(np.broadcast_arrays(radial * np.cos(phi), radial * np.sin(phi), z[:, None]), axis=-1)
    return xyz.reshape(-1, 3), np.repeat(weights / 24, 12)


def material_spectrum():
    spec = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    p, q = spec["planck_J_s"] / (1e-9 * np.array(spec["wavelength_nm"]))
    mass = spec["mass_u_for_design"] * spec["u_kg_for_design"]
    mh = mass * spec["planck_J_s"]
    mean_khz, span_khz = (p*p + q*q) / (2000*mh), p*q / (1000*mh)
    n, weights = directions()
    dot = n @ n.T
    weights2 = weights[:, None] * weights
    # Trace of two transverse projectors in the scalar state. The aligned
    # product uses a fixed z dipole on both photons, without an isotropy assumption.
    aligned = 1.5 * (1 - n[:, 2]**2)
    relative_laws = {"scalar": 0.75*(1 + dot**2), "aligned": np.outer(aligned, aligned),
                     "independent_unpolarized": np.ones_like(dot)}
    ratio = q / p
    kick = n[:, None, :] + ratio * n[None, :, :]
    kick2 = np.sum(kick**2, axis=-1)
    recovered_x = (kick2 - 1 - ratio**2) / (2*ratio)
    assert np.max(np.abs(recovered_x - dot)) < 2e-15
    g = (1 + np.sqrt(5)) / 2
    axes = np.array([[0,1,g],[0,1,-g],[1,g,0],[1,-g,0],[g,0,1],[-g,0,1]]) / np.sqrt(1+g*g)
    projections = kick @ axes.T
    assert np.max(np.abs(np.mean(projections**4, axis=-1)*5 - kick2**2)) < 1e-13
    assert np.max(np.abs(np.mean(projections**2, axis=-1)*3 - kick2)) < 1e-14
    results = {}
    for (name, density), expected in zip(relative_laws.items(), [0.10, 0.04, 0.0]):
        prob = weights2 * density
        assert abs(np.sum(prob) - 1) < 1e-12
        witness = np.sum(prob*(3*recovered_x**2-1)/2)
        holdout = np.sum(prob*(35*recovered_x**4-30*recovered_x**2+3)/8)
        assert abs(witness-expected) < 2e-13 and abs(holdout) < 2e-13
        sd = span_khz*np.sqrt(np.sum(prob*recovered_x**2))
        results[name] = {"W": expected, "P4_holdout": 0, "energy_over_h_sd_kHz": round(float(sd), 6)}
    return {"round": 2354, "regime": "predictions for material recoil; no recoil dataset used",
            "energy_over_h_mean_kHz": round(float(mean_khz), 6),
            "energy_over_h_half_width_kHz": round(float(span_khz), 6),
            "six_axis_fourth_moment_check": True, "states": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (json.dumps(material_spectrum(), indent=2, allow_nan=False) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        if output != dest.read_bytes():
            raise SystemExit("2354 mismatch")
    else:
        with dest.open("xb") as fp:
            fp.write(output)
    print("2354 recoil verified")
