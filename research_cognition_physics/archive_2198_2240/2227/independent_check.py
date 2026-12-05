"""Momentum-conserving recoil and the kinetic energy loan in the original 2225 work ladder."""
import argparse
import cmath
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = json.loads((HERE.parent / "2225/inputs.json").read_bytes())
B, R = OLD["work_top"], OLD["radiation_top"]
LEVEL = OLD["matter_levels"]
DEBIT = (LEVEL["B_daughter"]-LEVEL["A_daughter"], LEVEL["B_parent"]-LEVEL["A_parent"])
CREDIT = (LEVEL["A_parent"]-LEVEL["A_daughter"], LEVEL["B_parent"]-LEVEL["B_daughter"])
LEFT = ((1, 0), (-1, 1), (0, -1))
RIGHT = tuple((l,j) for j,l in LEFT)


def gibbs(top, ratio):
    weights = [Fraction(*ratio)**n for n in range(top+1)]
    norm = sum(weights)
    return [w/norm for w in weights]


def energy2(j,l):
    return j*j + l*l


def apply_visit(n,r,j,l,role,direction,wait,angle):
    other = 1-role
    n1,r1 = n-DEBIT[role], r+CREDIT[role]
    if n1 < 0 or r1 > R:
        return None
    sign = direction*(1-2*role)
    j1,l1 = j+sign,l-sign
    delta2 = energy2(j1,l1)-energy2(j,l)
    assert delta2 % 2 == 0 and j+l == j1+l1
    loan = delta2//2
    assert loan == 1+sign*(j-l)
    funded = n1-loan
    if not 0 <= funded <= B:
        return None
    total_during = funded+r1+energy2(j1,l1)/2
    assert total_during == n+r+(CREDIT[role]-DEBIT[role])+energy2(j,l)/2
    phase = cmath.exp(-1j*(wait*total_during + angle*funded))
    # The inverse impulse returns exactly the same two momenta and the same loan.
    assert (j1-sign, l1+sign) == (j,l)
    restored = funded+loan
    n2,r2 = restored-DEBIT[other], r1+CREDIT[other]
    if n2 < 0 or r2 > R:
        return None
    assert (n2,r2) == (n-sum(DEBIT), r+sum(CREDIT))
    return phase


def port(j,l,angle,wait=0.73,direction=1):
    coherence, accepted = 0j, Fraction()
    for n,pn in enumerate(gibbs(B,OLD["gibbs_ratio_work"])):
        for r,pr in enumerate(gibbs(R,OLD["gibbs_ratio_radiation"])):
            paths = [apply_visit(n,r,j,l,s,direction,wait,angle) for s in (0,1)]
            qualified = n >= sum(DEBIT) and r+sum(CREDIT) <= R
            assert all((path is not None) == qualified for path in paths)
            if qualified:
                accepted += pn*pr
                coherence += float(pn*pr)*paths[0]*paths[1].conjugate()
    coherence /= float(accepted)
    prediction = cmath.exp(2j*angle*(direction*(j-l)-1))
    assert abs(coherence-prediction) < 1e-12
    return coherence, accepted


def pair(value):
    return [round(value.real,12)+0.,round(value.imag,12)+0.]


def run():
    for measure in (lambda j,l:j,lambda j,l:l,lambda j,l:(j+l,energy2(j,l))):
        assert Counter(measure(*point) for point in LEFT) == Counter(measure(*point) for point in RIGHT)
    result = {}
    for angle_id in (1,3):
        phi = angle_id*math.pi/4
        m0,success = port(0,0,phi)
        mp,_ = port(1,0,phi)
        mm,_ = port(-1,0,phi)
        outputs = []
        for ensemble, a, b in ((LEFT,mp,mm),(RIGHT,mm,mp)):
            mean = sum(port(j,l,phi)[0] for j,l in ensemble)/3
            assert abs(mean - (2*a+b*b/m0)/3) < 1e-12
            flipped = sum(port(j,l,phi,direction=-1)[0] for j,l in ensemble)/3
            assert abs(flipped - (2*b+a*a/m0)/3) < 1e-12
            corrected = mean/m0
            outputs.append({"raw_complex_fringe":pair(mean),"reference_normalized":pair(corrected),
                            "accepted_and_positive_Y":round(float(success)*(1+corrected.imag)/2,12)})
        result[str(angle_id)] = {"reference_h_plus1":pair(mp),"reference_h_minus1":pair(mm),
                                 "reference_h_zero":pair(m0),"held_out_ensembles":outputs}
    assert result["1"]["reference_h_plus1"] == result["3"]["reference_h_plus1"]
    assert result["1"]["reference_h_minus1"] == result["3"]["reference_h_minus1"]
    for j,l in LEFT+RIGHT:
        for wait in (0,0.73,3):
            fringe,_ = port(j,l,0,wait)
            assert abs(fringe-1)<1e-12
    delta,visibility = .02,.9
    bound=(2*delta+(3*visibility*delta+delta**2)/(visibility-delta))/3
    return {"midcourse_angle_units_pi_over_four":result,"original_attempt_acceptance":round(float(success),12),
            "repayable_loan_range_in_gap_units":[-1,3],"unshifted_same_clock_Bell_given_delivery":1,
            "distance_between_the_two_h0_reference_fringes":abs(complex(*result["1"]["reference_h_zero"])-complex(*result["3"]["reference_h_zero"])),
            "holdout_prediction_error_cap_at_calibration_delta_0p02_and_gain_at_least_0p9":round(bound,12)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    computed=run()
    if parser.parse_args().check:
        assert computed == json.loads((HERE/"independent_results.json").read_bytes())
        print("2227 independent: both recoil partners, exact work repayment, phase holdouts verified.")
    else:
        print(json.dumps(computed,indent=2))
