"""Isotope survival after a finite excitation-energy window. No picture inputs."""
from argparse import ArgumentParser
from hashlib import sha256
from math import asin, cos, pi, sin, sqrt
from pathlib import Path
import json

# Haxton & Rule (2025), Table 2. Strength errors and branching errors there
# are not a covariance matrix and are not used for a fit here.
BINS = [
    ("7.42-8.00", .5097, .0287, .58, .04, .2604, .0240),
    ("8.00-8.46", .2935, .0185, .46, .04, .1208, .0130),
]


def angle(p):
    return asin(sqrt(p))


def survival_range(strong, eta):
    rotation = asin(eta)
    return (sin(max(0, angle(strong) - rotation))**2,
            sin(min(pi/2, angle(strong) + rotation))**2)


def check_sharp(strong, eta):
    # Bound is attained by 2 channels with final survival effects (1,0).
    # Adjust the weak vector's length by its projection onto S so the
    # absolute residual is the minimal distance from S to this ray.
    a, b = sqrt(strong), sqrt(1-strong)
    for target in survival_range(strong, eta):
        u, v = sqrt(target), sqrt(1-target)
        scale = a*u + b*v
        residual = ((a-scale*u)**2 + (b-scale*v)**2)**.5
        assert residual <= eta + 1e-12
        if 0 < target < 1:
            assert abs(residual - eta) < 1e-12


def equal_intensity_examples(f, h):
    strong = (sqrt(f), sqrt(1-f))
    tensor = (h*sqrt(1-f), -h*sqrt(f))
    fractions = []
    for sign in (-1, 1):
        weak = [s+sign*t for s,t in zip(strong,tensor)]
        q = [x*x for x in weak]
        assert abs(sum(q) - (1+h*h)) < 1e-12
        assert all(abs(w-sign*t-s) < 1e-12 for w,t,s in zip(weak,tensor,strong))
        fractions.append(q[0]/sum(q))
    return fractions


def cutoff(p, q):
    return sin((angle(p)-angle(q))/2)


def rounded(values):
    return [round(v,8) for v in values]


def compute():
    windows = {}
    for name, strong, ds, b, db, weak, dw in BINS:
        for eta in (.05, .1, .8):
            check_sharp(b, eta)
        windows[name] = {"pn_strength_and_width":[strong,ds],
            "reanalysed_em_branch_and_width":[b,db],
            "paper_tensorcorrected_surviving_weak_strength_and_width":[weak,dw],
            "strong_with_branch_only":round(strong*b,7),
            "relative_to_branch_only":round(weak/(strong*b),8),
            "weak_survival_if_eta_at_most_0p05":rounded(survival_range(b,.05)),
            "weak_survival_if_eta_at_most_0p10":rounded(survival_range(b,.10)),
            "fixed_norm_phase_flip_h0p1":rounded(equal_intensity_examples(b,.1)),
            "fixed_norm_phase_flip_h1":rounded(equal_intensity_examples(b,1))}
    p, q = BINS[0][3], BINS[1][3]
    eta = cutoff(p,q)
    midpoint = survival_range(p,eta)[0]
    assert abs(midpoint - survival_range(q,eta)[1]) < 1e-14
    return {"source_years":{"coincidence":1998,"binned_reanalysis":2025},
            "per_excitation_MeV":windows,
            "critical_relative_residual_central":round(eta,9),
            "equal_value_at_critical":round(midpoint,9),
            "critical_relative_residual_one_printed_width_box":round(cutoff(p-.04,q+.04),9),
            "Ejiri_table2_old_model_boron8_unbound_over_total":round(.34/12.9,8),
            "Ejiri_table2_old_model_unbound_over_all_solar":round(.34/131.7,8)}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(compute(), indent=2, sort_keys=True) + "\n").encode()
    if opts.check:
        if data != path.read_bytes():
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(data)
    print(sha256(data).hexdigest()[:12])
