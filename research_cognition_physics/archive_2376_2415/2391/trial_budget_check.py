"""Fixed-size decision on recorded qualifying returns, and a coarse-heat counterexample."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def binomial_cdf(n, p, last):
    mass = math.exp(n * math.log1p(-p))
    lower = [mass]
    for k in range(last):
        mass *= (n-k)/(k+1)*p/(1-p)
        lower.append(mass)
    return math.fsum(lower)


def calculate():
    model = json.loads((HERE/"results.json").read_bytes())["successor"]
    p0, p1 = [model[key]["second_output_given_two_authorized_contacts"]["decimal"] for key in ("X1","X3")]
    qualify = model["X1"]["flag_and_both_pages"]["decimal"]
    for n in range(1, 601):
        # Smallest integer threshold at which upper-error probability is at most 5 percent.
        lo, hi = 1, n+1
        while lo < hi:
            mid = (lo+hi)//2
            if 1-binomial_cdf(n,p0,mid-1) <= .05:
                hi = mid
            else:
                lo = mid+1
        k = lo
        error0 = 1-binomial_cdf(n,p0,k-1)
        error1 = binomial_cdf(n,p1,k-1)
        if error1 <= .05:
            break
    else:
        raise AssertionError("No qualifying fixed-size design")
    expected = n/qualify
    lo, hi = n, math.ceil(2*expected)
    while lo < hi:
        mid = (lo+hi)//2
        if binomial_cdf(mid,qualify,n-1) <= .01:
            hi = mid
        else:
            lo = mid+1
    assert binomial_cdf(lo-1,qualify,n-1) > .01
    # Without distinguishing 00 from 11, the same three heat bins and both
    # high-contrast flag parities admit a separable two-qubit preparation.
    examples = []
    for z in (.2,-.2):
        rho = np.diag([.21,.14,.44,.21])
        rho[1,2] = rho[2,1] = z
        ppt = rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        assert np.linalg.eigvalsh(rho).min() >= 0 and np.linalg.eigvalsh(ppt).min() > 0
        parity = np.trace(rho@np.eye(4)[[0,2,1,3]])
        examples.append(round(float(parity),9))
    return {"qualified_trials_minimum_fixed_nonrandomized_count_threshold": n,
            "decide_three_sites_if_at_least_excited": k, "type_I_II": [round(error0,9),round(error1,9)],
            "expected_starts_for_fixed_qualified_sample": expected,
            "startup_cap_at_most_one_percent_insufficient": lo,
            "separable_parities_with_only_three_heat_bins_known": examples}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    check = cli.parse_args().check
    raw = (json.dumps(calculate(),indent=2)+"\n").encode()
    path = HERE/"trial_budget_results.json"
    if check or path.exists():
        if raw != path.read_bytes():
            raise ValueError("Trial budget replay differs")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2391 trial budget",hashlib.sha256(raw).hexdigest()[:12])
