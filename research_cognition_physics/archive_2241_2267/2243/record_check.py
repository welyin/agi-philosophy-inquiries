"""Root/partner recovery allowed by a permanently readable phonon pulse."""
import argparse
import hashlib
import json
from math import exp, hypot, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def visibility_limits(gap, width):
    # Maximum Hellinger affinity for two equal population standard deviations.
    radius = hypot(width,gap/2)
    p = (1+gap/(2*radius))/2
    plus_mean = radius*(2*p-1)
    assert abs(2*plus_mean-gap) < 1e-12
    assert abs(radius**2-plus_mean**2-width**2) < 1e-12
    sharp = 2*sqrt(p*(1-p))
    assert abs(sharp-width/radius) < 1e-12
    gaussian = exp(-gap**2/(8*width**2))
    assert gaussian <= sharp + 1e-14
    return gaussian,sharp


def whole(affinity, first, second):
    return (1+sqrt(first*second)*affinity+sqrt((1-first)*(1-second)))/2


def f(value):
    return float(f"{value:.10g}")


def solve():
    detector = json.loads((HERE/"inputs.json").read_bytes())["source"]["SLAC"]
    gap, gap_down, _ = detector["collected_photon_eV"]
    width, _, width_up = detector["resolution_eV"]
    lo,hi = gap-gap_down,width+width_up
    rows = {}
    for name, values in (("published_fit_central", (gap,width)),
                         ("rectangular_least_separation", (lo,hi))):
        model, moments = visibility_limits(*values)
        rows[name] = {
            "branch_mean_difference_and_standard_deviation_eV":list(values),
            "gaussian_Bell_ceiling_if_every_trial_qualifies":f(whole(model,1,1)),
            "two_moments_Bell_ceiling_if_every_trial_qualifies":f(whole(moments,1,1)),
            "example_acceptance_1_8_and_1_2_gaussian_Bell_ceiling_in_all_trials":
                f(whole(model,1/8,1/2)),
            "assumes_phase_controlled_input_and_classical_record_sealed":True,
        }
    assert whole(1,1,1)==1 and whole(0,1,1)==.5
    assert whole(0,0,0)==1
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=(json.dumps(solve(),indent=2)+"\n").encode()
    path=HERE/"record_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != json.loads(data):
            raise ValueError("2243 sealed record check changed")
    else:
        path.write_bytes(data)
    print("2243 sealed record",hashlib.sha256(data).hexdigest()[:12])
