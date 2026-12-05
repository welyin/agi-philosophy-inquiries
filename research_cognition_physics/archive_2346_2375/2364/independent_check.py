"""Avella first-window bias and Laiho exact parity bounds from two measured moments."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path


HERE=Path(__file__).resolve().parent


def simple(value):
    return float(f"{float(value):.11g}")


def moments(prob):
    return (sum(prob),sum(n*p for n,p in enumerate(prob)),
            sum(n*(n-1)*p for n,p in enumerate(prob)),
            sum((-1)**n*p for n,p in enumerate(prob)))


def evidence():
    triggered=list(map(F,["5069000","50200","118"]))
    delayed=list(map(F,["5103000","14600","23.9"]))
    p0=triggered[0]/sum(triggered)
    q0=delayed[0]/sum(delayed)
    xi=F("0.98794")
    gamma=(1-p0/q0)/xi
    gain=(1-xi*gamma)/xi
    max_blank_drift=F("0.00003")/gain
    inferred_when_left_larger=(1-(1-xi*gamma)*(1+max_blank_drift))/xi
    assert gamma-inferred_when_left_larger==F("0.00003")

    mu,g2=F("1.086"),F("0.21")
    f2=g2*mu**2
    upper=1-2*mu+2*f2
    lower=-1+2*(3*(mu-1)-f2)
    upper_prob=[1-mu+f2/2,mu-f2,f2/2]
    lower_prob=[F(0),1-(3*(mu-1)-f2)-(f2/2-mu+1),3*(mu-1)-f2,f2/2-mu+1]
    assert min(upper_prob+lower_prob)>=0
    assert moments(upper_prob)==(1,mu,f2,upper)
    assert moments(lower_prob)==(1,mu,f2,lower)
    for n in range(80):
        assert int(n==1)>=n-n*(n-1)
        assert int(n%2==0)>=(n-1)*(3-n)
    # Across this rectangle upper expression decreases with mean and increases with g2.
    min_mean,max_mean=F("1.084"),F("1.088")
    max_g2=F("0.24")
    assert 4*max_g2*max_mean<2
    robust=1-2*min_mean+2*max_g2*min_mean**2
    return {"Avella_same_trace_p0_triggered_delayed":[simple(p0),simple(q0)],
            "Avella_table_rounded_zero_peak_efficiency":simple(gamma),
            "fractional_delayed_baseline_mismatch_for_one_quoted_error":simple(max_blank_drift),
            "herald_synchronous_spurious_extra_count_probability_equivalent":simple(xi*gamma),
            "Laiho_measured_CAR":12.6,"Laiho_CAR_based_mean_check":simple(1/(1-1/F("12.6"))),
            "Laiho_heralded_number_mean":simple(mu),"normalized_second_factorial":simple(g2),
            "factorial_second":simple(f2),"single_photon_probability_lower":simple(mu-f2),
            "sharp_parity_interval":[simple(lower),simple(upper)],
            "distributions_at_lower_and_upper":[list(map(simple,lower_prob)),list(map(simple,upper_prob))],
            "parity_upper_inside_marginal_error_rectangle":simple(robust)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evidence(),indent=2)+"\n").encode()
    dst=HERE/"independent_results.json"
    if args.check:
        if dst.read_bytes()!=raw:
            raise SystemExit("2364 independent mismatch")
    else:
        with dst.open("xb") as f:
            f.write(raw)
    print("2364 independent",hashlib.sha256(raw).hexdigest()[:12])
