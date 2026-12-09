"""Equal source spectra and distinct named-port responses in a cubic spring material."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")


def models():
    walsh = np.array([[1, 1, 1, 1], [1, 1, -1, -1],
                      [1, -1, 1, -1], [1, -1, -1, 1]], dtype=float)/2
    swap = np.eye(4)[[0, 2, 1, 3]]
    axis = np.ones(3)/math.sqrt(3)
    cross = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])/math.sqrt(3)
    rot = np.eye(4)
    rot[1:, 1:] = (np.eye(3)/4 + 3*np.outer(axis, axis)/4
                   + math.sqrt(15)/4*cross)
    return {"original": walsh, "automorphism": swap @ walsh, "rewired": rot @ walsh}


def run():
    spectra, self_read = {}, {}
    p = np.diag([1, 0, 0, 0])
    grade = np.diag([0, 4, 5, 6])
    rows = {}
    for name, u in models().items():
        bare = u @ grade @ u.T
        assert np.allclose(u.T @ u, np.eye(4)) and np.allclose(bare.sum(axis=0), 0)
        springs = np.array([-bare[i, j] for i in range(4) for j in range(i+1, 4)])
        assert np.min(springs) > 0
        klein = [np.eye(4)[[i ^ a for i in range(4)]] for a in (1, 2, 3)]
        symmetry = all(np.allclose(t.T @ bare @ t, bare) for t in klein)
        for s in (0, 0.04, 0.3, 1, 4, 8, 12):
            h = bare+s*p
            eig = np.linalg.eigvalsh(h)
            chi00 = np.linalg.inv(h-(2+0.005j)**2*np.eye(4))[0, 0]
            if s not in spectra:
                spectra[s], self_read[s] = eig, chi00
            assert np.allclose(eig, spectra[s]) and abs(self_read[s]-chi00) < 1e-10
        h = bare+p
        unwindowed = np.linalg.solve(h-4*np.eye(4), np.eye(4)[:, 0])
        assert np.allclose(unwindowed, u[:, 1]/u[0, 1])
        windowed = np.linalg.solve(h-(2+0.005j)**2*np.eye(4), np.eye(4)[:, 0])
        tail = math.exp(-0.005*4000)/(0.005*math.sqrt(np.linalg.eigvalsh(h)[0]))
        rows[name] = {"edge_springs_in_01_02_03_12_13_23_order": springs.round(9).tolist(),
                      "same_fixed_Klein_label_translations": symmetry,
                      "static_bare_port0_mode_weights": (u[0, :]**2).round(8).tolist(),
                      "remote10_at_omega2": round(float(unwindowed[1]), 8),
                      "remote10_at_omega2_plus_0p005i":
                          [round(float(x), 8) for x in (windowed[1].real, windowed[1].imag)],
                      "time_window_tail_absolute_bound_T4000": round(tail, 11)}
    return {"unit_mass_and_spring_scale": 1, "local_squared_frequencies": [0, 4, 5, 6],
            "all_four_small_k_squared_frequency_slopes": [0.25]*4,
            "omega_squared_at_k_pi_over3_0_0": spectra[1].round(8).tolist(),
            "source00_at_omega2_plus_0p005i":
                [round(float(x), 8) for x in (self_read[1].real, self_read[1].imag)],
            "three_materials": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    if args.check:
        if data != json.loads(OUT.read_text(encoding="utf-8")):
            raise SystemExit("3114 independent output mismatch")
        print("3114 independent checks passed")
    else:
        OUT.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
