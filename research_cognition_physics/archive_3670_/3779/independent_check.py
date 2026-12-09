"""No postselection: plus, minus, missing at each initial event-ready flag."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def single_axis(p1, m1, p2, m2):
    lo = max(p1,p2)
    hi = 1-max(m1,m2)
    return {
        "minimum_positive_fraction":lo,
        "maximum_positive_fraction":hi,
        "largest_complementary_event_sum":max(p1+m2,p2+m1),
        "park_preflag_normalized_Mermin":4*(p1-m1),
        "moving_preflag_normalized_Mermin":4*(p2-m2)
    }


def model(p):
    t = p["equal_total_time_ns"]*1e-9
    s = math.exp(-p["common_erasure_rate_per_s"]*t)
    v = math.exp(-p["common_phase_decay_rate_per_s"]*t)
    bias = p["systematic_abs_bound_per_event_probability"]
    alpha = p["one_sided_error"]
    rows = {}
    for tau in p["motion_time_ns"]:
        u0 = s*v
        u1 = u0*math.exp(-p["optional_moving_decay_A_ns"]/tau)
        plus_park, minus_motion = (s+u0)/2,(s-u1)/2
        sprob=plus_park+minus_motion
        delta=sprob-1
        # Per-arm absolute bias b gives total 2b in either the null or target.
        gap=delta/2-2*bias
        n=math.ceil(-math.log(alpha) / gap**2) if gap>0 else None
        crit=-tau*math.log1p(-2*(1-s)/u0)
        rows[str(tau)]={
            "s_both":s,"signed_full_flag_means":[u0,u1],
            "positive_park_event_rate":plus_park,"negative_motion_event_rate":minus_motion,
            "complementary_event_sum":sprob,"minimum_preselection_score_change":max(0,2*delta),
            "effective_A_ns_above_which_selection_only_fails_at_population_level":crit,
            "decision_threshold":1+delta/2,"independent_initial_flags_per_arm":n,
            "one_sided_error_bound":math.exp(-n*gap**2) if n else None,
            "systematic_bias_ceiling_per_event_for_two_design_power":delta/4
        }
    ex=p["loss_only_example"]
    simple=single_axis(ex["parked_plus"],ex["parked_minus"],ex["moving_plus"],ex["moving_minus"])
    assert math.isclose(simple["minimum_positive_fraction"],simple["maximum_positive_fraction"])
    assert simple["moving_preflag_normalized_Mermin"] < 2*math.sqrt(2) < simple["park_preflag_normalized_Mermin"]
    # Explicit common GHZ+/- ensemble with opposed loss masks.
    raw=simple["minimum_positive_fraction"]
    simple["true_park_retention_given_plus_minus"]=[ex["parked_plus"]/raw,ex["parked_minus"]/(1-raw)]
    simple["true_motion_retention_given_plus_minus"]=[ex["moving_plus"]/raw,ex["moving_minus"]/(1-raw)]
    for rates in [simple["true_park_retention_given_plus_minus"], simple["true_motion_retention_given_plus_minus"]]:
        assert all(0 <= x <=1+1e-14 for x in rates)
    q=p["two_quadrature_example"]
    z0=complex(*q["park"])
    z1=complex(*q["motion"])
    assert abs(z0)<=q["s_park"] and abs(z1)<=q["s_motion"]
    directions = {}
    for deg in (0,90,q["independent_analysis_axis_deg"]):
        rad=math.radians(deg)
        dunit=complex(math.cos(rad),math.sin(rad))
        directions[str(deg)] = (q["s_park"]+q["s_motion"]+((z0-z1)*dunit.conjugate()).real)/2
    return {"loss_selection_only_quantum_example":simple,"registered_motion_examples":rows,
            "additional_quadrature_example_directional_complementary_event_sums":directions}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,int):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=3e-12,abs_tol=1e-13)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=model(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    dst=HERE/"independent_results.json"
    if args.check:
        compare(out,json.loads(dst.read_text(encoding="utf8")))
        print("3779 no-postselection bounds, common-state loss masks and independent witness axis verified")
    else:
        dst.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
