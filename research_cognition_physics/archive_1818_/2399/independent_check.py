"""Simultaneous finite-hand and material-return read in a stationary ring ensemble."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import numpy as np


def sectors():
    clock = np.zeros((3, 3))
    clock[0, 1] = clock[1, 0] = clock[1, 2] = clock[2, 1] = 1
    result = []
    for sign in (1, -1):
        matrix = clock.copy()
        matrix[2, 0] = matrix[0, 2] = sign
        eigs, vecs = np.linalg.eigh(matrix)
        result.append((eigs, abs(vecs[0])**2))
    return result


def evaluate():
    spectrum = sectors()
    period = 2*np.pi
    target = period/3
    rows = []
    for size in (3, 6, 12, 21, 24, 48):
        # Periodic trapezoid is exact for this finite Fourier polynomial.
        x = target + period*np.arange(8*(size+5))/(8*(size+5))
        pointer = abs(np.exp(-1j*np.outer(x-target, np.arange(size))).mean(axis=1))**2
        plus, minus = [np.exp(-1j*np.outer(x, e)) @ w for e, w in spectrum]
        assert np.max(abs(abs(plus)-abs(minus))) < 2e-12
        yield_numeric = (pointer*abs(plus)**2).mean()
        coefficient = np.mean(pointer*plus*minus.conj())/yield_numeric * np.exp(-2j*target)
        def weight(k):
            return F(max(size-k, 0), size)
        den = 5 + 4*weight(3)
        passed = den/(9*size)
        vis = (weight(4)+4*weight(1)+4*weight(2))/den
        error = (1-vis)/2
        assert abs(yield_numeric-float(passed)) < 1e-12
        assert abs(coefficient-float(vis)) < 1e-12
        assert size<4 or error == F(2, 9*size-12)
        # Physical input A occupied; G swaps A and B.
        held = (1-error)*F(1,4)+error*F(3,4)
        direct = np.mean(pointer*abs((plus+minus)/2)**2)/yield_numeric
        assert abs(direct-float(held)) < 1e-12
        rows.append({"levels":size, "acceptance":str(passed),
                     "relative_parity_visibility":str(vis),
                     "worst_trace_distance_including_old_partner":str(error),
                     "initially_occupied_A_still_occupied":str(held)})
    e = .2
    f = (np.exp(-2j*e)+2*np.exp(1j*e))/3
    hand = float((1+2*np.cos(e))**2/9)
    distance = abs(f.imag)/abs(f)
    assert rows[0]["acceptance"] == "5/27" and rows[0]["initially_occupied_A_still_occupied"] == "3/10"
    assert F(rows[3]["worst_trace_distance_including_old_partner"]) > F(1,100)
    assert F(rows[4]["worst_trace_distance_including_old_partner"]) <= F(1,100)
    return {"stationary_initial_common_epoch":rows,
            "first_multiple_of_three_at_one_percent":24,
            "guaranteed_time_window_abs_J_dt_over_hbar":e,
            "window_joint_acceptance_lower":round(hand*abs(f)**2,10),
            "conditional_trace_distance_upper":round(float(distance),10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    path = Path(__file__).with_name("independent_results.json")
    blob = (json.dumps(evaluate(), indent=2)+"\n").encode()
    if checking or path.exists():
        assert path.read_bytes() == blob
    else:
        with path.open("xb") as stream:
            stream.write(blob)
    print("2399 independent", hashlib.sha256(blob).hexdigest()[:12])
