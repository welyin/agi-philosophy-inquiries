"""London-wall mode slopes and an independent Nb phase-velocity transfer."""
import argparse
import json
import math
from pathlib import Path


def cutoff(plate_spacing, penetration):
    lo, hi = 0., math.pi / plate_spacing
    for _ in range(80):
        q = (lo + hi) / 2
        if q * plate_spacing / 2 + math.asin(q * penetration) > math.pi / 2:
            hi = q
        else:
            lo = q
    return (lo + hi) / 2


def calculate():
    d, penetration, c = 1e-3, 1e-7, 299792458.
    q = cutoff(d, penetration)
    denom = d + 2 * penetration / math.sqrt(1 - (q * penetration) ** 2)
    estimated_slope = (cutoff(d * 1.00001, penetration) -
                       cutoff(d * .99999, penetration)) / (d * .00002)
    assert math.isclose(estimated_slope, -q / denom, rel_tol=2e-9)
    # Table I in Inomata et al. arXiv:0911.4536, with v/c in percent.
    a = [(39.31, .03), (41.28, .04), (42.21, .04), (42.71, .03)]
    b_anchor = (42.72, .02)
    b_targets = [(39.32, .02), (41.26, .02), (42.27, .03)]
    predictions = []
    for thickness, av, actual in zip([.05, .1, .2], a[:3], b_targets):
        pred = b_anchor[0] * av[0] / a[-1][0]
        lo = (b_anchor[0]-b_anchor[1])*(av[0]-av[1])/(a[-1][0]+a[-1][1])
        hi = (b_anchor[0]+b_anchor[1])*(av[0]+av[1])/(a[-1][0]-a[-1][1])
        predictions.append({"film_micrometers": thickness, "predicted_percent_c": pred,
                            "all_input_widths_box": [lo, hi], "observed_percent_c": actual})
    return {"illustrative_London_halfspaces": {"gap_m": d, "penetration_m": penetration,
            "cutoff_PEC_Hz": c / (2*d), "cutoff_TE1_Hz": c*q / (2*math.pi),
            "TEM_v_over_c": 1 / math.sqrt(1+2*penetration/d),
            "TEM_Fd_over_U_fixed_k": -penetration / (d+2*penetration),
            "TE1_Fd_over_U_at_cutoff": d/denom},
            "CPW_A_to_B_different_end_couplers": predictions,
            "total_L_times_C_thin_over_thick_A": (a[-1][0] / a[0][0])**2}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded(v) for v in value]
    return float(format(value, ".10g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    numbers = rounded(calculate())
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == numbers
        print("3113 independent London plate and Nb holdout verified")
    else:
        target.write_text(json.dumps(numbers,indent=2) + "\n",encoding="utf-8")

