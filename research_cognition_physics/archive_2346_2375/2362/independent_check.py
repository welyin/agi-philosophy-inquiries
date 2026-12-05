"""Conditional same-site moment bounds for two transmissions and a spin-wave return."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path


def two_point(lo, hi, mean):
    prob_lo = (hi-mean)/(hi-lo)
    return [(lo,prob_lo),(hi,1-prob_lo)]


def moment(dist, n):
    return sum(weight*x**n for x,weight in dist)


def show(x):
    return float(f"{float(x):.10g}")


def calculate():
    # Chen et al., retrieval mode, 1 microsecond. Dimensionless moments use
    # the intracavity normalization and the additional shared-weight contract.
    data = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"), parse_float=F)
    t, minus, plus = data["weak_corrected_g2_central_minus_plus"]
    m, m_error = data["fig4_before_outcoupling_e_fold_source_ref"]
    s = 1/m
    mean = t+s/2
    low = two_point(0,t/mean,mean)
    high = two_point((mean-t)/(1-mean),1,mean)
    assert all(moment(d,1)==mean and moment(d,2)==t for d in (low,high))
    lo,hi = moment(low,4),moment(high,4)
    assert lo == t**3/mean**2 and lo > t*t
    corners = [(a,b,a-(a+b/2)**2) for a in (t-minus,t+plus)
               for b in (1/(m+m_error),1/(m-m_error))]
    assert min(v for a,b,v in corners)>0
    # A second compatible distribution within the authors' on-resonance
    # nominal antinode cooperativity. Its moments agree, fourth moment differs.
    a = 1/(1+F("8.6"))
    second = two_point(a,(t-a*mean)/(mean-a),mean)
    assert moment(second,2)==t and lo < moment(second,4) < hi
    return {"round":2362, "scope":"predictions if the fitted attenuation and weak transmission sample the same spatial weights",
            "T":show(t),"S":show(s),"mean_amplitude":show(mean),
            "amplitude_variance":show(t-mean**2),"minimum_variance_in_one_printed_width_box":show(min(v for _,_,v in corners)),
            "two_probe_transmission_shared_fixed_site_limits":[show(lo),show(hi)],
            "lower_limit_with_nominal_antinode_cutoff":show(moment(second,4)),
            "independent_fresh_sites_two_probe_probability":show(t*t),
            "same_collective_mode_and_one_transmitted_probe":show(mean**2),
            "same_collective_mode_and_two_transmitted_probes":show(t*t)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    out=Path(__file__).with_name("independent_results.json")
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    if cli.parse_args().check:
        if out.read_bytes()!=raw:
            raise SystemExit("2362 moment bound mismatch")
    else:
        with out.open("xb") as f:
            f.write(raw)
    print("2362 shared spatial weights and two-probe holdout verified")
