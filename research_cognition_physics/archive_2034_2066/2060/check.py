"""Closed cycles of measured acceleration ratios; exact rectangle projections in log-ratio space."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
UNIT = CFG["unit_eta"]


def interval(datum, widths):
    center, half = datum
    return center-widths*half, center+widths*half


def log_ratio(eta):
    return 2*math.atanh(UNIT*eta/2)/UNIT


def from_log(x):
    return 2*math.tanh(UNIT*x/2)/UNIT


def sub(a,b):
    return a[0]-b[1],a[1]-b[0]


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def intersect(a,b):
    result = max(a[0],b[0]),min(a[1],b[1])
    assert result[0]<=result[1]
    return result


def projected(width):
    ll,lh,hl,hh = [tuple(map(log_ratio,interval(data,width)))
                    for data in CFG["eta_central_halfwidth"]]
    b = tuple(map(log_ratio,interval(CFG["bragg_87_low_minus_high"],width)))
    low85_route = sub(lh,ll)
    high85_route = sub(hh,hl)
    joint_b = intersect(low85_route,b) if width else None
    ans={"HH_forecast_from_first_three_eta":list(map(from_log,add(hl,low85_route))),
         "observed_HH_eta":list(map(from_log,hh)),
         "87_low_minus_high_from_low85":low85_route,
         "87_low_minus_high_from_high85_if_no_pair_term":high85_route,
         "Bragg_87_low_minus_high":b,
         "HH_pair_only_log_contrast_from_Raman":sub(high85_route,low85_route),
         "HH_forecast_from_HL_and_Bragg_only_eta":list(map(from_log,add(hl,b)))}
    if joint_b is not None:
        ans["shared_87_low_minus_high"] = joint_b
        ans["HH_pair_only_log_contrast_with_Bragg"] = sub(high85_route,joint_b)
        ans["HH_prediction_without_pair_term_with_Bragg_eta"] = list(map(from_log,add(hl,joint_b)))
    return ans


def clock_bridge(width):
    (nu85,nu87) = [interval(k,width) for k in CFG["clock_splitting_Hz_85_87"]]
    (m85,m87) = [interval(k,width) for k in CFG["isotope_mass_u_85_87"]]
    chi=(nu87[0]*m85[0]/(nu85[1]*m87[1]),nu87[1]*m85[1]/(nu85[0]*m87[0]))
    slope=[(1-k)/(1+k) for k in chi]
    ll,lh,hl,hh=[tuple(map(log_ratio,interval(d,width))) for d in CFG["eta_central_halfwidth"]]
    train = sub(hl,lh)
    products = [f*x for f in slope for x in train]
    prediction = min(products),max(products)
    observed = sub(hh,ll)
    return {"upper_response_87_over_85_if_common_coefficient":chi,
            "mixed_to_diagonal_slope":sorted(slope),"mixed_log_contrast":train,
            "diagonal_log_contrast_prediction":prediction,"diagonal_log_contrast_observed":observed,
            "observed_minus_prediction":sub(observed,prediction)}


def test_pair():
    ll,lh,hl,hh = CFG["log_ratios_witness_1e10"]
    k=hh-hl-lh+ll
    assert abs(k-CFG["benchmark_HH_only_log_contrast_1e10"])<1e-12
    ell=[ll,lh,hl,hh]
    for data,x in zip(CFG["eta_central_halfwidth"],ell):
        bounds=interval(data,2)
        assert bounds[0]<=from_log(x)<=bounds[1]
    true_b=lh-ll
    bragg = interval(CFG["bragg_87_low_minus_high"],2)
    assert true_b<bragg[0]
    a0 = CFG["illustration_standard_gravity_m_s2"]
    m85,m87=[c[0]*CFG["atomic_mass_kg_for_illustration"] for c in CFG["isotope_mass_u_85_87"]]
    a85H=a0*math.exp(UNIT*hl)
    a87H=a0*math.exp(-UNIT*true_b)
    target=math.exp(UNIT*hh)
    # An internal equal and opposite force, for a matched pair in the HH branch.
    force=a85H*math.expm1(k*UNIT)/(1/m85+target/m87)
    assert abs((a85H+force/m85)/(a87H-force/m87)-target)<5e-16
    return {"four_Raman_log_ratios":ell,"bare_87_low_minus_high":true_b,
            "HH_joint_increment":k,"equal_opposite_force_N_illustration":force,
            "relative_acceleration_added_m_s2":force*(1/m85+1/m87)}


def clean(obj):
    if isinstance(obj,float):
        return float(format(obj,".12g"))
    if isinstance(obj,(list,tuple)):
        return [clean(x) for x in obj]
    if isinstance(obj,dict):
        return {k:clean(x) for k,x in obj.items()}
    return obj


def calculate():
    results={str(n):projected(n) for n in [0,1,2]}
    drive=CFG["benchmark_HH_only_log_contrast_1e10"]
    assert results["2"]["HH_pair_only_log_contrast_from_Raman"][1]>drive
    assert results["2"]["HH_pair_only_log_contrast_with_Bragg"][1]<drive
    return clean({"round":2060,"eta_and_log_units":UNIT,"rectangles":results,
                  "spectroscopic_energy_scale_holdout":{str(n):clock_bridge(n) for n in [0,1,2]},
                  "conservative_matched_pair":test_pair(),
                  "minimum_extra_transfer_or_bragg_displacement_for_positive_benchmark_at_two_widths":
                      drive-results["2"]["HH_pair_only_log_contrast_with_Bragg"][1]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes())==json.loads(data)
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
