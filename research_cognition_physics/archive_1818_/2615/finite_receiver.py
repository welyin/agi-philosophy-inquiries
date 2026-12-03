"""Conditional optical reading, independently propagated through a finite pencil."""
from itertools import product
import argparse
import hashlib
import json
import math
from pathlib import Path


def finite_area(counts, centers, duration, one_packet):
    # Propagate the optical scale from its specified future terminal conditions.
    r, slope = 1.0, 0.0
    right_edge = centers[-1] + 1.0
    for count, center in reversed(list(zip(counts, centers))):
        r -= (right_edge-center-duration/2)*slope
        if count:
            frequency = math.sqrt(one_packet * count / duration)
            c, s = math.cos(frequency*duration), math.sin(frequency*duration)
            r, slope = c*r-s*slope/frequency, frequency*s*r+c*slope
        else:
            r -= duration*slope
        right_edge = center-duration/2
    r -= right_edge*slope
    return 1-r*r


def compute():
    settings = json.loads((Path(__file__).with_name("inputs.json")).read_text(encoding="utf-8"))
    centers = settings["weights"]
    duration, delta = 0.25, 0.001
    optical = {}
    occupations = list(product((0,1),repeat=len(centers)))
    for counts in occupations:
        area = finite_area(counts,centers,duration,delta)
        u = delta*sum(w*n for w,n in zip(centers,counts))
        assert 2*u-3*u*u-1e-13 <= area <= 2*u+1e-13
        optical[counts] = area
    largest = 0.
    worst = None
    class_spread = {}
    for initial in occupations:
        for received in occupations:
            signed = tuple(a-b for a,b in zip(received,initial))
            moment = sum(w*q for w,q in zip(centers,signed))
            actual = (optical[received]-optical[initial])/(2*delta)
            assert round(actual) == moment
            key = (sum(signed),moment)
            class_spread.setdefault(key,[]).append(actual)
            if abs(actual-moment)>largest:
                largest,worst=abs(actual-moment),[initial,received]
    u_max = delta*sum(centers)
    bound = 3*u_max**2/(2*delta)
    assert largest <= bound < 0.5
    return {"occupation_pairs":len(occupations)**2,
            "maximum_strength":u_max, "duration":duration, "integrated_rate_per_packet":delta,
            "conservative_error_in_normalized_difference":round(bound,10),
            "realized_maximum_error":round(largest,10),"worst_pair":list(map(list,worst)),
            "maximum_readout_spread_at_identical_macroscopic_records":
                round(max(max(vals)-min(vals) for vals in class_spread.values()),10),
            "robust_additional_absolute_error_strictly_below":round(.5-bound,10)}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    target=Path(__file__).with_name("finite_receiver_results.json")
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
