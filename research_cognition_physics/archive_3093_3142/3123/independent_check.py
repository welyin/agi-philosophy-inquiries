"""Two-body spectrum and two distinct mechanical weights in a 2D contact gas."""

import argparse
import json
import math
from pathlib import Path


def psi_and_slope(x):
    # Use recurrence to positive large argument; then Bernoulli asymptotics.
    offset, derivative_offset = 0., 0.
    while x < 16:
        offset -= 1 / x
        derivative_offset += 1 / x**2
        x += 1
    s = 1 / x
    psi = math.log(x) - s / 2 - s**2 / 12 + s**4 / 120 - s**6 / 252 + s**8 / 240
    derivative = s + s**2 / 2 + s**3 / 6 - s**5 / 30 + s**7 / 42 - s**9 / 30
    return psi + offset, derivative + derivative_offset


def levels(omega, bound_energy):
    rhs = math.log(bound_energy / (2 * omega))
    spectrum = []
    for lower, upper in [(1e-9, 100), (-1 + 1e-9, -1e-9)]:
        for _ in range(80):
            mid = (lower + upper) / 2
            if psi_and_slope(mid)[0] < rhs:
                lower = mid
            else:
                upper = mid
        x = (lower + upper) / 2
        psi, slope = psi_and_slope(x)
        assert abs(psi - rhs) < 1e-9
        e = omega * (1 - 2 * x)
        force = 2 * e + 4 * omega / slope
        spectrum.append((e, force))
    return spectrum


def compute():
    records = []
    eps = .0001
    for eb in [.1, 2., 10.]:
        for omega in [1.]:
            state0, state1 = levels(omega, eb)
            gap, force_gap = [b - a for a, b in zip(state0, state1)]
            def spacing(log_size, cotune=False):
                scale = math.exp(-2 * log_size)
                a, b = levels(omega * scale, eb * (scale if cotune else 1))
                return b[0] - a[0]
            fixed = (spacing(-eps) - spacing(eps)) / (2 * eps)
            tuned = (spacing(-eps, True) - spacing(eps, True)) / (2 * eps)
            assert abs(fixed - force_gap) < 2e-7 and abs(tuned / gap - 2) < 1e-7
            records.append({
                "binding_energy_over_initial_hbar_omega": eb,
                "relative_s_wave_gap_over_hbar_omega": round(gap, 8),
                "relative_fixed_binding_source_per_gap": round(force_gap / gap, 8),
                "source_per_gap_from_fixed_binding_finite_difference": round(fixed / gap, 8),
                "source_per_gap_from_cotuned_binding_finite_difference": round(tuned / gap, 8),
                "COM_source_per_gap": 2,
            })
    return {"two_body_design_spectra": records, "many_body_separate_experiment": {
        "paper": "10.1103/PhysRevLett.121.120402", "reference_from_trap_dipole": 2.,
        "reported_strong_coupling_breathing_over_trap_approx": 2.05,
        "relative_departure_percent_approx": round((2.05 / 2 - 1) * 100, 2),
    }}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = compute()
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3123 independent result mismatch")
        print("3123 independent check OK")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
