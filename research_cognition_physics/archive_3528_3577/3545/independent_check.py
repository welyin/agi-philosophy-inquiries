"""Two-body Schrödinger matching and ordered three-fermion packet readouts."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(3)
PERM = (EYE[[1, 0, 2]], EYE[[0, 2, 1]])
LEFT_DOWN = np.array([1, 0, 0])
HALF_RANGE = 1.0


def inside(p, height, half):
    wave = np.sqrt(p*p-height+0j)
    phase = 2*half*wave
    return np.cos(phase), 2*half*np.sinc(phase/np.pi)


def match_height(u0, c, half):
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi)/2
        _, sin_over_k = inside(u0/2, mid, half)
        if mid*sin_over_k.real > c:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def amplitudes(u, c, box):
    if box is None:
        return -1j*c/(u+1j*c), u/(u+1j*c)
    height, a = box
    p = u/2
    cs, sk = inside(p, height, a)
    t = np.exp(-2j*a*p)/(cs-1j*(2*p*p-height)*sk/(2*p))
    r = height*sk/(2j*p)*t
    # Match both wave and its derivative from -a to +a.
    left_in, left_ref = np.exp(-1j*p*a), r*np.exp(1j*p*a)
    left, deriv = left_in+left_ref, 1j*p*(left_in-left_ref)
    right = t*np.exp(1j*p*a)
    assert np.max(abs(cs*left+sk*deriv-right)) < 2e-12
    assert np.max(abs(-(p*p-height)*sk*left+cs*deriv-1j*p*right)) < 2e-12
    assert np.max(abs(abs(r)**2 + abs(t)**2 - 1)) < 1e-12
    return r, t


def history(k, c, box, second):
    u = k[:, 0] - k[:, 1]
    v = k[:, 1] - k[:, 2]
    sequence = [(0, u), (1, u+v), (0, v)]
    if second:
        sequence = [(1, v), (0, u+v), (1, u)]
    state = np.broadcast_to(LEFT_DOWN, (len(k), 3)).copy()
    for pair, diff in sequence:
        ref, trans = amplitudes(diff, c, box)
        state = ref[:, None]*state - trans[:, None]*(state @ PERM[pair])
    return state


def calculate(cfg, order):
    u0 = cfg["calibration_relative_wave_number"]
    c = u0*math.sqrt(1/cfg["calibration_swap_probability"] - 1)
    center = np.array(cfg["rapidities"])
    box = (match_height(u0, c, HALF_RANGE), HALF_RANGE)
    rc, tc = amplitudes(u0, c, None)
    rb, tb = amplitudes(u0, c, box)
    assert abs(rb/rc-tb/tc) < 1e-12
    x, w = np.polynomial.legendre.leggauss(order)
    weight_1d = w*np.cos(np.pi*x/2)**2
    assert abs(weight_1d.sum()-1) < 2e-10
    weight_1d /= weight_1d.sum()
    weights = np.prod(list(itertools.product(weight_1d, repeat=3)), axis=1)
    cells = center+cfg["packet_half_width"]*np.array(list(itertools.product(x, repeat=3)))
    stats = {}
    for label, potential in [("delta", None), ("square", box)]:
        outputs = []
        for second in (False, True):
            psi = history(cells, c, potential, second)
            prob = weights @ (abs(psi)**2)
            assert abs(sum(prob)-1) < 1e-12
            shifts = []
            for axis in np.eye(3):
                dk = 1e-5
                grad = (history(cells+dk*axis, c, potential, second) -
                        history(cells-dk*axis, c, potential, second))/(2*dk)
                shifts.append(float(weights @ (1j*np.sum(psi.conj()*grad,axis=1)).real))
            assert abs(sum(shifts)) < 3e-9
            outputs.append({"spin_down_sorted_slots": prob.tolist(),
                            "packet_displacement_by_original_rapidity": shifts})
        r, t = amplitudes(np.array([center[0]-center[1], center[1]-center[2],
                                    center[0]-center[2]]), c, potential)
        xx = -t/r
        stats[label] = {"central_additivity_defect_imag": float((xx[0]+xx[1]-xx[2]).imag),
                        "first_12": outputs[0], "first_23": outputs[1]}
    return {"calibrator_u": u0, "contact_c": c, "half_range": HALF_RANGE,
            "positive_square_height": box[0], "common_extra_phase_at_calibration_rad": float(np.angle(tb/tc)),
            "initial_spin": "down at leftmost ordered position", "tests": stats}


def matches(a, b, tol):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, str):
        return a == b
    return abs(a-b) < tol


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    val = calculate(cfg, 12)
    assert matches(val, calculate(cfg, 9), 2e-8)
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert matches(val, json.loads(path.read_text(encoding="utf-8")), 3e-9)
        print("3545 independent finite-range collision orders OK")
    else:
        path.write_text(json.dumps(val, indent=2)+"\n", encoding="utf-8")
