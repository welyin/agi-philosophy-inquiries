"""Use two independently observed rotational jump rates to test a common field gain."""
import argparse
import hashlib
import json
import math
from pathlib import Path

H = 6.62607015e-34
KB = 1.380649e-23
C = 299792458.
EPS0 = 8.8541878128e-12
BR = 142.5017779e9
D = 17.81e-30
OBS = ((.244,.008),(.527,.015))


def upward(j, dipole, temperature, nu):
    omega = 2*math.pi*nu
    occupation = 1/math.expm1(H*nu/(KB*temperature))
    angular_fraction = (j+1)/(2*j+1)
    return (omega**3*dipole**2/(3*math.pi*EPS0*(H/(2*math.pi))*C**3)
            *angular_fraction*occupation)


def ratio(t, n1, n2):
    return upward(1,D,t,n2)/upward(0,D,t,n1)


def calculate():
    n1,n2 = 2*BR,4*BR
    g1,g2 = (upward(j,D,300.,nu) for j,nu in enumerate((n1,n2)))
    r = ratio(300.,n1,n2)
    assert abs(r - (16/3)/(math.exp(H*n1/(KB*300.))+1))<1e-12
    (a,da),(b,db) = OBS
    # nu^3/(exp(h nu/kT)-1) is increasing throughout this box.
    # The upper-to-lower-frequency ratio increases with T.
    lo,hi=.999,1.001
    rmin=ratio(250.,hi*n1,lo*n2)
    rmax=ratio(350.,lo*n1,hi*n2)
    driftbox=[(b-2*db)/(a+2*da)/rmax,(b+2*db)/(a-2*da)/rmin]
    effective_t=H*n1/(KB*math.log((16/3)/(b/a)-1))
    correction=(b/a)/r
    inferred_dipole=D*math.sqrt(a/upward(0,D,effective_t,n1))
    assert 0<driftbox[0]<correction<driftbox[1]<.96
    assert abs(ratio(effective_t,n1,n2)-b/a)<1e-12
    assert abs(upward(1,inferred_dipole,effective_t,n2)-b)<1e-12
    return {
      "schema":"2204.independent.v1",
      "collopy_2023_dipole_Cm_and_95pct_half_width":[D,.63e-30],
      "liu_2024_measured_upward_rates_per_s_and_published_errors":OBS,
      "rigid_rotor_line_centers_GHz":[n1/1e9,n2/1e9],
      "isotropic_300K_upward_rates_per_s":[g1,g2],
      "first_line_calibrated_second_rate_per_s":a*r,
      "heldout_minus_prediction_per_s":b-a*r,
      "heldout_over_prediction_central":correction,
      "conditional_missing_fraction_line2_min_central":1-correction,
      "two_printed_widths_T250_350K_line_centers_0p1pct":{
        "ideal_ratio":[rmin,rmax],"observed_line2_over_line1_response":driftbox,
        "upper_observed_second_rate":b+2*db,"lower_predicted_second_rate":(a-2*da)*rmin,
        "conditional_missing_fraction_line2_min":1-driftbox[1]},
      "equal_registration_two_line_shape_temperature_K":effective_t,
      "equal_registration_unit_gain_dipole_Cm":inferred_dipole,
      "dipole_only_95pct_range_300K_rate01":[upward(0,d,300.,n1) for d in (D-.63e-30,D+.63e-30)]}


def normalized(obj):
    if isinstance(obj,float):
        return float(format(obj,'.12g'))
    if isinstance(obj,(list,tuple)):
        return [normalized(v) for v in obj]
    if isinstance(obj,dict):
        return {k:normalized(v) for k,v in obj.items()}
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=normalized(calculate())
    body=json.dumps(out,indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    if args.check:
        frozen=json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf-8-sig"))
        assert out==frozen
        print("2204 independent OK",hashlib.sha256(body.encode()).hexdigest()[:12])
    else:
        print(body,end="")

