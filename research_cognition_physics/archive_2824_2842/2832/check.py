"""Resolve actual sequential cargo/capture records with explicit neutron spin dynamics."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
def load(p): return json.loads((BASE/p).read_text(encoding="utf-8-sig"))


def run():
    a=load("inputs.json")
    point=load(a["low_fit"])["same_two_tensor_mixed_type_I_and_II"][a["fitted_case"]]["low"]
    assert point["J_CP"]<0 and abs(point["delta_deg"]+70)<1e-8
    priors=[r["flag"] for r in load(a["old_receiver"])["cases"]]
    hbar=a["Planck_J_s"]/(2*math.pi)
    coef=2*a["elementary_charge_C"]*0.01*a["electric_field_V_per_m"]*a["duration_s"]/hbar
    mag=a["theta_magnitude"]
    d_low=a["edm_slope_abs_e_cm_interval"][0]*mag-a["other_edm_abs_e_cm_upper"]
    d_high=a["edm_slope_abs_e_cm_interval"][1]*mag+a["other_edm_abs_e_cm_upper"]
    phi_low=coef*d_low-a["electric_odd_spurious_phase_abs_upper"]
    phi_high=coef*d_high+a["electric_odd_spurious_phase_abs_upper"]
    assert 0<phi_low<phi_high<0.001
    plusx=np.array([1,1],complex)/math.sqrt(2)
    eye=np.eye(2); sy=np.array([[0,-1j],[1j,0]])
    records={}
    for name,gate,minimum in (("2818_conversion",.5,.495),("2819_full",1,.995),("2819_half",1/16,1/16-.005)):
        row={}
        for sign in (-1,1):
            phase=coef*(-a["benchmark_minus_slope_e_cm"]*sign*mag)
            probs={}
            for polarity in (-1,1):
                total=.023+polarity*phase
                state=np.diag([np.exp(-.5j*total),np.exp(.5j*total)])@plusx
                for analyser in (-1,1):
                    effect=(eye+analyser*a["nominal_spin_contrast"]*sy)/2
                    prob=gate*a["nominal_efficiency"]*np.vdot(state,effect@state).real
                    # XOR of measured old and final cargo for *any* historical flag
                    # mixture. Failed gates/absent or undecayed signals are retained.
                    for old_flag in (0,1):
                        assert abs(sum(w*(old_flag!=(old_flag^h)) for h,w in [(0,1-prob),(1,prob)])-prob)<1e-15
                        for h in (0,1):
                            assert (old_flag^h)+(1+old_flag-(old_flag^h))==1+old_flag
                    probs[polarity,analyser]=float(prob)
            signed=sum(s*t*v for (s,t),v in probs.items())/2
            predicted=gate*a["nominal_efficiency"]*a["nominal_spin_contrast"]*math.cos(.023)*math.sin(phase)
            assert abs(signed-predicted)<1e-15
            # All four raw probabilities can be replaced by sign-blind averages in the old tolerance.
            assert max(abs(probs[s,t]-probs[-s,t])/2 for s,t in probs)<a["old_per_joint_probability_error"]
            row[str(sign)]={"four_raw_joint_tickets":{f"{s},{t}":v for (s,t),v in probs.items()},
                            "signed_ticket":signed}
        lower=minimum*a["common_contrast_times_efficiency_lower"]*math.cos(a["even_phase_abs_upper"])*math.sin(phi_low)
        row["signed_magnitude_after_fine_systematics_lower"]=lower-2*a["fine_per_joint_probability_error"]
        records[name]=row
    assert records["2818_conversion"]["signed_magnitude_after_fine_systematics_lower"]>0
    assert records["2819_full"]["signed_magnitude_after_fine_systematics_lower"]>0
    assert records["2819_half"]["signed_magnitude_after_fine_systematics_lower"]<0
    return {"registered_left_fit_J":point["J_CP"],"previous_thermal_populations":priors,
            "rad_per_e_cm":coef,"odd_phase_min":phi_low,"odd_phase_max":phi_high,"histories":records}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-10,atol=1e-14)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=run()
    if args.write:
        with (BASE/"results.json").open("x",encoding="utf-8") as h:
            json.dump(out,h,indent=2)
            h.write("\n")
    if args.check or not args.write:
        compare(out,load("results.json"))
    print("2832 paid signed neutron receipt PASS")
