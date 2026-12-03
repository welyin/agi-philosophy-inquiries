"""Tagged NC propagation and the inclusive neutral-current projector."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rotate(n, i, j, theta, phase=0):
    r = np.eye(n, dtype=complex)
    c, s = math.cos(theta), math.sin(theta)
    r[i, i] = r[j, j] = c
    r[i, j] = s * np.exp(-1j * phase)
    r[j, i] = -r[i, j].conjugate()
    return r


def observables(x, dm41):
    # Illustrative vacuum parameters. Ratios of path length to energy have km/GeV.
    u3 = rotate(4, 1, 2, .84) @ rotate(4, 0, 2, .15, 1.17) @ rotate(4, 0, 1, .59)
    u = rotate(4, 1, 3, math.asin(math.sqrt(x))) @ u3
    active = np.diag([1, 1, 1, 0])
    current = u.conj().T @ active @ u
    electron, muon = u[0].conj(), u[1].conj()
    assert np.linalg.norm(current @ current - current) < 1e-14
    assert np.linalg.norm(current @ electron - electron) < 1e-14
    masses = np.array([0, 7.5e-5, 2.5e-3, dm41])
    samples = {}
    for length, energy in [(1, 2), (810, 2), (810, 1.3)]:
        ph = np.exp(-2j * 1.26693 * masses * length / energy)
        detected = np.linalg.norm(current @ (ph * muon)) ** 2
        a3 = np.dot(np.abs(u3[1]) ** 2, ph)
        lost = x * (1 - x) * abs(ph[3] - a3) ** 2
        assert abs(1 - detected - lost) < 1e-14
        samples[f"{length}km_{energy}GeV"] = round(float(lost), 10)
    # Nondegenerate in this example: dephasing all four mass phases.
    meansq = sum(abs(u[3, i] * u[1, i].conjugate()) ** 2 for i in range(4))
    return {"Q": round(float(np.trace(current @ current).real), 10),
            "electron_interference": round(float(np.vdot(electron, current @ electron).real), 10),
            "vacuum_mu_to_s": samples, "infinite_LE_mean": round(float(meansq), 10)}


def run():
    counts = {"nu": [889, 917.87, 144.72], "anti": [222, 205.16, 31.22]}
    backgrounds = [12.2, 3.6, 2.2, 8.7]
    return {"round": 1913, "three_flavor_embedded": observables(0., .5),
            "four_light_example": observables(.2, .5),
            "nova_2021": {"far_candidates": 121, "background_table_II": backgrounds,
                          "signal_pred": 95.5, "R_from_printed_means": round((121-sum(backgrounds))/95.5, 8),
                          "profiled_upper_Umu4sq_table_III_at_0p5": .175},
            "nova_2026": {"FD_NC_candidates_prediction_uncertainty": counts,
                          "flux_control_ND_nu_e_candidates": 827,
                          "small_excluded_region_approx_center_dmsq_and_sinsq24": [.002, .04]},
            "sources": ["https://arxiv.org/abs/2106.04673", "https://arxiv.org/abs/2609.08900",
                        "https://zenodo.org/records/22678622"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = (json.dumps(run(), sort_keys=True, indent=2) + "\n").encode()
    file = HERE / "independent_results.json"
    if args.check:
        if file.read_bytes() != out:
            raise SystemExit("comparison failed")
    else:
        file.write_bytes(out)
    print(hashlib.sha256(out).hexdigest()[:12])


if __name__ == "__main__":
    main()
