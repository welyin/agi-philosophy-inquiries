"""Positive material penalty, transverse wave stiffness, and static source transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def eigenvalue(n, harmonic, spacing):
    return (2 * math.sin(math.pi * harmonic / n) / spacing)**2


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    kappa, penalty = cfg["shear_stiffness"], cfg["curvature_penalty"]
    a, eps = cfg["spacing"], cfg["maximum_relative_error"]
    boxes = []
    for n in cfg["box_cells"]:
        d = eigenvalue(n, 1, a)
        margin = penalty*d/kappa - 1
        boxes.append({"cells": n, "fundamental_stiffness": d*kappa*margin,
                      "static_relative_error": 1/margin if margin > 0 else None,
                      "minimum_penalty_for_tolerance": kappa*(1+1/eps)/d})
    n = cfg["fixed_box"]
    indices = np.arange(n)
    identity = np.eye(n)
    lap = (2*identity - np.roll(identity, 1, axis=1) - np.roll(identity, -1, axis=1))/a**2
    # The uniform scalar is outside the test. Fix its mean only for the matrix inversion.
    hessian = penalty*lap@lap - kappa*lap
    augmented = hessian + np.ones((n, n))/n
    def mode_result(j):
        q = cfg["source_rms"] * math.sqrt(2) * np.cos(2*math.pi*j*indices/n)
        assert abs(np.mean(q)) < 1e-16
        s = np.linalg.solve(augmented, penalty*lap@q)
        delta = lap@s-q
        energy = 0.5*(penalty * np.dot(delta,delta) - kappa*np.dot(s,lap@s))
        generalized_force = penalty*np.dot(q, delta)
        assert math.isclose(2*energy, -generalized_force, rel_tol=5e-9)
        d = eigenvalue(n,j,a)
        gain = np.dot(q,lap@s) / np.dot(q,q)
        assert math.isclose(gain, penalty*d/(penalty*d-kappa), rel_tol=2e-10)
        return {"harmonic":j, "curvature_to_source":float(gain),
                "energy_at_equilibrium":float(energy),
                "transverse_angular_frequency":math.sqrt(kappa*d/cfg["inertia"])}
    cal = mode_result(cfg["calibration_harmonic"])
    targets = [mode_result(j) for j in cfg["heldout_harmonics"]]
    for target in targets:
        target["gain_after_single_harmonic_calibration"] = target["curvature_to_source"]/cal["curvature_to_source"]
    # A volume-sensitive material can be tuned to make the calibration exact.
    reference_stiffness = kappa*eigenvalue(n, cfg["calibration_harmonic"], a)
    assert reference_stiffness > kappa**2/(4*penalty)
    stabilized = []
    for j in [cfg["calibration_harmonic"], *cfg["heldout_harmonics"]]:
        d = eigenvalue(n, j, a)
        gain = penalty*d**2/(reference_stiffness-kappa*d+penalty*d**2)
        stabilized.append({"harmonic":j, "volume_stiffness":reference_stiffness, "curvature_to_source":gain})
    return {"box_tests":boxes, "calibration":cal, "heldout":targets, "stabilized":stabilized}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        frozen = json.loads((HERE/"results.json").read_text(encoding="utf8"))
        for key in ("box_tests","heldout","calibration","stabilized"):
            rows = [result[key]] if key == "calibration" else result[key]
            refs = [frozen[key]] if key == "calibration" else frozen[key]
            for row, reference in zip(rows, refs, strict=True):
                assert row.keys() == reference.keys()
                for name,value in row.items():
                    if value is None:
                        assert reference[name] is None
                    else:
                        assert math.isclose(value, reference[name], rel_tol=1e-8, abs_tol=1e-17)
        print("3062 static transfer, source work and finite-range stability verified")
    else:
        print(json.dumps(result, indent=2))
