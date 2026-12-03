"""Sharp joint-state fidelity bounds when a second test reads only one spin branch."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def bounds(s, f):
    if not .5 < s <= 1 or not 0 <= f <= 1:
        raise ValueError("The cone certificate assumes s>1/2 and a conditional probability")
    theta = math.acos(math.sqrt(f))
    delta = math.asin(math.sqrt((1-s)/s))
    near = max(0, theta-delta)
    far = min(math.pi/2, theta+delta)
    return s*math.cos(far)**2, s*math.cos(near)**2, (far, near)


def direction(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def saturating_state(s, f, angle):
    # Motion coordinates span target Bell and an orthogonal physical state.
    # Spin coordinates are up-up, down-down, up-down, down-up.
    up, down, mixed, _ = np.eye(4)
    plus = (up+down)/math.sqrt(2)
    minus = (up-down)/math.sqrt(2)
    a = math.sqrt(s)*direction(angle)
    beta = direction(math.acos(math.sqrt(f)))
    e = np.dot(a, beta)*beta - a
    spare = max(0, 1-s-np.dot(e, e))
    psi = np.outer(plus, a) + np.outer(minus, e) + np.outer(mixed, [math.sqrt(spare), 0])
    assert abs(np.linalg.norm(psi)**2 - 1) < 1e-11
    good = plus @ psi
    selected = up @ psi
    assert abs(good @ good - s) < 1e-11
    assert abs(selected[0]**2 / (selected @ selected) - f) < 1e-11
    return good[0]**2, selected @ selected


def run():
    inp = json.loads((HERE / "inputs.json").read_bytes())
    s = inp["spin_Bell_fidelity"]
    f = inp["motion_Bell_fidelity_given_both_up"]
    lo, hi, angles = bounds(s, f)
    selected = []
    for angle, target in zip(angles, (lo, hi)):
        actual, rate = saturating_state(s, f, angle)
        assert abs(actual-target) < 1e-12
        selected.append(round(float(rate), 9))
    for s_test in (.51, .61, .84, .93, .999, 1.0):
        for f_test in (0, .12, .25, .51, .8, 1):
            low, high, test_angles = bounds(s_test, f_test)
            for angle, target in zip(test_angles, (low, high)):
                assert abs(saturating_state(s_test, f_test, angle)[0]-target) < 1e-11
    # Positive detection efficiency for a motion-dependent loss counterexample.
    # The entire target-spin component has orthogonal motion, hence joint overlap zero.
    bad_survival = (1-s)*(1-f)/(s*f)
    assert 0 < bad_survival < 1 and abs((1-s)/(1-s+s*bad_survival) - f) < 1e-12
    return {
        "same_preparation_spin_only_selection": {
            "sharp_joint_fidelity": [round(lo,9), round(hi,9)],
            "upup_rates_in_saturating_models": selected,
            "product_of_reported_central_numbers": round(s*f,9),
            "if_both_printed_errors_are_rectangular_tolerances_only":
                {"conservative_lower": round(bounds(s-inp["spin_uncertainty"],
                    f-inp["motion_uncertainty"])[0],9),
                 "conservative_upper_from_spin_alone": round(s+inp["spin_uncertainty"],9)}},
        "spin_and_motion_dependent_selection_example":
            {"joint_fidelity": 0, "relative_survival_for_wrong_motion": round(bad_survival,9)},
        "experimental_joint_projector_directly_reported_in_these_two_numbers": False
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "results.json"
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    if parser.parse_args().check:
        if dest.read_bytes() != payload:
            raise ValueError("Joint-state bounds changed")
    else:
        dest.write_bytes(payload)
    print("2110 conditional motional readout and simultaneous spin target", hashlib.sha256(payload).hexdigest()[:12])
