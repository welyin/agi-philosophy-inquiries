"""Interval certificate for two energy shells and phase-sensitive process holdouts."""
import argparse
import cmath
from fractions import Fraction
import hashlib
import itertools
import json
from math import acos, cos, pi, sin, sqrt
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
LEGACY = runpy.run_path(str(HERE.parent / "2173" / "check.py"))
FIXED = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def shell_check(excitation):
    zero, one = LEGACY["ZERO"], LEGACY["ONE"]
    add, mul, neg, trig = [LEGACY[name] for name in ("add", "times", "minus", "trig")]
    words = [k for k in range(8) if k.bit_count() <= excitation]
    mat = [[one if a == b else zero for b in words] for a in words]
    target = [list(row) for row in mat]
    if excitation == 2:
        left, right = words.index(3), words.index(5)
        target[left], target[right] = target[right], target[left]
        target[0][0] = neg(one)
    sites = FIXED["native"]["site_masks"]
    angles = FIXED["native"]["pulse_angles"]
    for bit, angle in zip(itertools.cycle(sites), angles):
        for index, word in enumerate(words):
            if word & bit or word.bit_count() == excitation:
                continue
            up = words.index(word | bit)
            c, s = trig(angle, excitation - word.bit_count())
            a, b = mat[index], mat[up]
            mat[index] = [add(mul(c, i), neg(mul(s, j))) for i, j in zip(a, b)]
            mat[up] = [add(mul(s, i), mul(c, j)) for i, j in zip(a, b)]
    return LEGACY["frobenius_units"](mat, target)


def branches(history, phase):
    p = Fraction(FIXED["preparation"]["bath_eigenweight"])
    c2 = Fraction(FIXED["preparation"]["cos2_per_round"])
    zero_rail, hot_rail = sqrt(1-p), sqrt(p)*cmath.exp(1j*phase)
    for page in history:
        zero_rail, hot_rail = ((0, hot_rail*sqrt(1-c2)) if page
                               else (zero_rail, hot_rail*sqrt(c2)))
    return zero_rail, hot_rail


# One excitation shared among the three physical leaves; order A,B,C.
LOGICAL = ((1/sqrt(6), 1/sqrt(6), -2/sqrt(6)),
           (1/sqrt(2), -1/sqrt(2), 0.0))


def leaf_circuit(history, phase, transmission):
    left, right = branches(history, phase)
    columns = []
    for ket in LOGICAL:
        # Successful filter output, then R(-pi/4), a full physical swap of
        # leaves A,B controlled by the hot rail, R(pi/4), output rail r.
        a = [(transmission*left + right)*x/sqrt(2) for x in ket]
        b = [(-transmission*left + right)*x/sqrt(2) for x in ket]
        b[0], b[1] = b[1], b[0]
        out = [(v-w)/sqrt(2) for v, w in zip(a, b)]
        col = [sum(u*v for u, v in zip(basis, out)) for basis in LOGICAL]
        assert abs(sum(abs(e)**2 for e in col)-sum(abs(e)**2 for e in out)) < 1e-12
        columns.append(col)
    return columns


def bell_numbers(columns, phase):
    # Norm of the subnormalized two-party Choi ket and squared projection
    # on (|00>+exp(i phi)|11>)/sqrt(2).
    prob = sum(abs(v)**2 for col in columns for v in col)/2
    fidelity_weight = abs(columns[0][0]+columns[1][1]*cmath.exp(-1j*phase))**2/4
    return prob, fidelity_weight


def run():
    p = Fraction(FIXED["preparation"]["bath_eigenweight"])
    c2 = Fraction(FIXED["preparation"]["cos2_per_round"])
    n = FIXED["preparation"]["heat_rounds"]
    overlap = p*c2**n
    hit = p-overlap
    q = min(1-p, overlap)
    assert p == Fraction(1, 4) and n == 2 and 1-p >= overlap
    transmission = sqrt(overlap/(1-p))
    sampled = {}
    for phase_over_pi in FIXED["holdout"]["blind_phases_over_pi"] + ["0", "1/3", "1"]:
        phi = pi*Fraction(phase_over_pi)
        totals = [0.0]*4
        for h in itertools.product((0, 1), repeat=n):
            col = leaf_circuit(h, phi, transmission)
            prob, fweight = bell_numbers(col, phi)
            totals[0] += prob
            totals[1] += fweight
            if not any(h):
                totals[2] += prob
                totals[3] += fweight
                assert abs(col[0][0]-sqrt(q)) < 1e-12
                assert abs(col[1][1]-sqrt(q)*cmath.exp(1j*phi)) < 1e-12
            assert abs(col[0][1])+abs(col[1][0]) < 1e-12
        assert max(abs(a-b) for a, b in zip(totals, (q+hit/2, q+hit/4, q, q))) < 1e-12
        sampled[phase_over_pi] = [round(x, 10) for x in totals]
    bounds = {str(e): shell_check(e) for e in (1, 2)}
    signed = {}
    for name, offsets in (("aligned", (0,)), ("scrambled", (0, pi))):
        joint = 0.0
        for sign, delta in itertools.product((-1, 1), offsets):
            col = leaf_circuit([0]*n, sign*pi/2 + delta, transmission)
            accept = sum(abs(v)**2 for cc in col for v in cc)/2
            xy_weight = (col[0][0].conjugate()*col[1][1]).imag
            joint += (accept+sign*xy_weight)/(4*len(offsets))
        signed[name] = round(joint, 12)
    assert signed == {"aligned": float(q), "scrambled": float(q/2)}
    scale = LEGACY["D"]
    assert max(bounds.values()) < scale//10**12
    use_time = sum(abs(Fraction(a)) for a in FIXED["native"]["pulse_angles"])
    rounds = {}
    for count in (0, 1, 2, 4, 8):
        paid = p*(1-c2**count)
        success = min(1-p, p*c2**count)
        if p <= Fraction(1, 2):
            assert paid+success == p
        rounds[str(count)] = {"ever_paid": str(paid), "exact_full_rate": str(success),
                              "zero_history_conditional_rate": str(success/(1-paid))}
    jitter = float(Fraction(FIXED["holdout"]["max_phase_error_radians"]))
    return {
        "source_total_clock_excitation": 1, "rounds": rounds,
        "zero_clock_arm_filter_transmission_amplitude": round(transmission, 12),
        "filter_angle_rad": round(acos(transmission), 12),
        "pulse_count": len(FIXED["native"]["pulse_angles"]),
        "sum_abs_native_angles_exact": str(use_time),
        "frobenius_upper_numerators_at_1e_minus30": bounds,
        "bell_probe_order": ["terminal_rail_only", "terminal_rail_and_rotated_Bell",
                             "timely_zero_and_rail", "timely_zero_and_rail_and_rotated_Bell"],
        "bell_probe_by_phase_over_pi": sampled,
        "signed_XY_correct_and_accepted_ideal": str(q),
        "signed_XY_correct_and_accepted_scrambled": str(q/2),
        "signed_XY_measured_joint_from_leaf_matrices": signed,
        "accepted_conditional_Bell_with_bounded_jitter_min": round((1+cos(jitter))/2, 12),
        "late_page_naive_flag_conditional_Bell": str((q+hit/4)/(q+hit/2)),
        "positive_history_exact_universal_probability": "0",
        "late_all_pages_exact_universal_probability": "0"}


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    data = (json.dumps(run(), sort_keys=True, indent=2)+"\n").encode()
    path = HERE / "results.json"
    if args.parse_args().check:
        if path.read_bytes() != data:
            raise SystemExit("stored 2180 results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
