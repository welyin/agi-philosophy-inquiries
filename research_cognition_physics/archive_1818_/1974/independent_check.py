"""Real five-/four-state optical pulses completing the R1972 isolated odd page."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
P = np.array([1., 1.])/math.sqrt(2)
M = np.array([1., -1.])/math.sqrt(2)


def calculate():
    first = runpy.run_path(str(HERE.parent / "1970" / "check.py"))
    proto = runpy.run_path(str(HERE.parent / "1971" / "check.py"))
    material = runpy.run_path(str(HERE.parent / "1968" / "check.py"))
    emit, pulse = first["emission"], first["pulse"]
    code, flip = proto["physical_pair"](material)
    analyse = proto["analyse"](pulse)
    four = np.eye(4)
    def absorption(r, q):
        return pulse(r*proto["exchange"](four[2], four[0])
                     + q*proto["exchange"](four[3], four[1]))
    bs = np.array([[.5, 1/math.sqrt(2), .5],
                   [1/math.sqrt(2), 0, -1/math.sqrt(2)],
                   [.5, -1/math.sqrt(2), .5]])
    split = np.array([0., 1., 0.])
    even = np.array([1., 0., 1.])/math.sqrt(2)
    back = bs.T @ split
    np.testing.assert_allclose(back, [M[0], 0, M[1]], atol=2e-13)
    residual = []
    for r in (1, -1):
        for i, s in enumerate((1, -1)):
            restore = analyse.conj().T @ np.r_[0., 0., back[[0, 2]]]
            np.testing.assert_allclose(restore, 1j*four[1], atol=2e-13)
            replay = absorption(r, -s).conj().T @ np.r_[0., 0., restore[:2]]
            np.testing.assert_allclose(replay, s*four[1], atol=2e-13)
            fresh = emit(s, -s)
            np.testing.assert_allclose(fresh, s*M, atol=2e-13)
            for j, q in enumerate((1, -1)):
                excited = absorption(r, q) @ np.r_[emit(s, r), 0., 0.]
                flags = (analyse @ np.r_[excited[2:], 0., 0.])[2:]
                pair_pump = np.column_stack([
                    flags[0] * (flip @ code[:, j]), flags[1] * code[:, j]])
                # Radiation output coordinates: two unaltered even-bin ports and one
                # whole-frequency single photon. The even-bin two-photon vector is even.
                deposited = np.insert(pair_pump, 1, 0., axis=1) @ bs.T
                joint = np.column_stack([deposited[:, [0, 2]], deposited[:, 1]*replay[1]])
                kind = np.array([P[j]*even[0], P[j]*even[2], M[j]])
                wanted = np.outer(code[:, 1-i], kind)
                residual.append(float(np.linalg.norm(joint-wanted)))
    assert max(residual) < 2e-12
    probs = {}
    for pe in (0, .2, .5, .8, 1):
        v = np.sqrt([pe, 1-pe])
        overlap = float(abs(np.vdot(v, v[::-1]))**2)
        assert abs(overlap - (1-(2*pe-1)**2)) < 1e-12
        probs[str(pe)] = round(overlap, 12)
    return {"old_material_two_reference_signs_two_target_signs_two_stock_signs": len(residual),
            "whole_map_max_residual_rounded_12_places": round(max(residual), 12),
            "odd_page_inverse_emission_one_photon_output_path": 1,
            "two_conjugate_target_ends_fresh_pump_output": "s * (1,-1)/sqrt(2)",
            "equal_energy_pump_and_single_output_in_half_quantum_units": [2, 2],
            "sharp_upper_whole_return_by_even_parity_weight": probs,
            "two_independent_90_percent_returns_per_genuine_odd_page": .9**2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    body = json.dumps(result, indent=2, sort_keys=True) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(body, encoding="utf-8")
    print("1974 independent", hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
