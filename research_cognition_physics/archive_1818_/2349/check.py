"""Infer an uncalibrated clock ratio and an energy-to-geometry scale from finite pulse cuts."""
import argparse
from decimal import Decimal as D, localcontext
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes(),parse_float=D,parse_int=D)


def ratio(d):
    return (2*d+1)*(d+2)**2/((2*d+3)*d*d)


def fit(v,eta,step,r):
    observed=(v[0]-v[1])/(v[1]-v[2])
    assert observed>1
    low,high=D(0),D(1)
    while ratio(high)>observed:
        high*=2
    for _ in range(225):
        mid=(low+high)/2
        if ratio(mid)>observed:
            low=mid
        else:
            high=mid
    d=(low+high)/2
    q=(v[0]-v[1])/(1/d**2-1/(d+1)**2)
    p=v[0]-q/d**2
    assert p>0 and q>0
    gain=(eta/p).sqrt()
    b=(eta*q/(p*(1-eta))).sqrt()
    return {"d":d,"offset":p,"amplitude":q,"gain":gain,"scale":step*b/r,
            "initial_inner_lapse":d/b,"heldout":p+q/(d+3)**2}


def analyze(r,s,a,step,scale,gain):
    eta=r/s
    inner=[a+j*step/(r*scale) for j in range(4)]
    assert D(0)<min(inner)<=max(inner)<=1
    outer=[(1-eta+eta*value**2).sqrt() for value in inner]
    v=[(b/(gain*x))**2 for b,x in zip(outer,inner)]
    fitted=fit(v[:3],eta,step,r)
    for key,expected in (("gain",gain),("scale",scale),("initial_inner_lapse",a),("heldout",v[3])):
        assert abs(fitted[key]-expected) < D("1e-40")
    curvature=v[0]-2*v[1]+v[2]
    # Line joining cuts 0 and 2 differs at cut 1 by exactly curvature/2.
    # Shifting this line down by curvature/4 is the optimal affine error.
    affine_residuals=[curvature/4,-curvature/4,curvature/4]
    slope=(v[2]-v[0])/2
    assert all(abs(h-(v[j]-(v[0]-curvature/4+j*slope)))<D("1e-47")
               for j,h in enumerate(affine_residuals))
    # Construct other positive P,Q,d passing both first cuts exactly.
    competitors=[]
    for fraction in (D("0.99"),D("1.01"),D("0.8"),D("1.2")):
        h=fraction*fitted["d"]
        q=(v[0]-v[1])/(1/h**2-1/(h+1)**2)
        p=v[0]-q/h**2
        if p<=0:
            continue
        b=(eta*q/(p*(1-eta))).sqrt()
        if (h+3)/b<=1:
            competitors.append({"d_factor":float(fraction),"source_scale":float(step*b/r),
                "source_clock_gain":float((eta/p).sqrt()),
                "fourth_cut_minus_true":float(p+q/(h+3)**2-v[3])})
    assert competitors
    return {"clock_inverse_squares":[float(x) for x in v],
            "recovered":{key:float(fitted[key]) for key in ("scale","gain","initial_inner_lapse","heldout")},
            "curvature":float(curvature),"per_clock_value_error_to_distinguish_affine":float(curvature/4),
            "two_cut_competitors":competitors,
            "outer_full_local_fluence":float(s*scale*(outer[-1]-outer[0])),
            "conditional_mass_length_change":float(r*(inner[-1]**2-inner[0]**2)/2)}


def compute():
    cfg=load(HERE/"inputs.json")
    transfer=load(HERE/cfg["parent_transfer"])
    budget=load(HERE/cfg["parent_limits"])
    old=load(HERE/cfg["parent_shell"])
    e=transfer["active_payment"]["inner_local"]
    r,s=old["radii"]["inner"],old["radii"]["outer"]
    # Flat central cavity junction, in the parent's G=c=1 units.
    initial_a=1-(old["new_static_fixture"]["inner_proper_mass_length_base"]+e)/r
    gain=D(cfg["synthetic_constant_receiver_gain"])
    case=analyze(r,s,initial_a,e/cfg["energy_steps_in_paid_pulse"],D(1),gain)
    tolerance=budget["single_squared_arrival_rate_error"]/gain**2
    case["archived_timing_error_in_current_units"]=float(tolerance)
    case["ratio_archived_error_to_affine_discrimination_threshold"]=float(tolerance)/case["per_clock_value_error_to_distinguish_affine"]
    assert case["ratio_archived_error_to_affine_discrimination_threshold"]>100
    assert abs(case["outer_full_local_fluence"]-float(transfer["active_payment"]["outer_local"]))<6e-14
    y={k:D(v) for k,v in cfg["resolved_demonstration"].items()}
    resolved=analyze(y["inner_radius"],y["outer_radius"],y["initial_inner_lapse"],y["energy_step"],
                     y["energy_per_radius_lapse"],y["constant_receiver_gain"])
    return {"round":2349,"same_paid_old_shell":case,"finite_window_demo":resolved,
            "active_fraction_per_original_parent":str(transfer["source_denominators"]["per_raw_parent"]),
            "observed_events":0}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    with localcontext() as ctx:
        ctx.prec=74
        data=(json.dumps(compute(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert data==path.read_bytes()
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2349",sha256(data).hexdigest()[:12])
