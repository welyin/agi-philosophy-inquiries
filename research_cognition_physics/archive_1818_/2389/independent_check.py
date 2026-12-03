"""Reconstruct leakage and total resistance; check exact full-boundary contact ambiguity."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def star_schur(w, resistance, tip_conductance):
    # Units MK/W and microW/K. Reference is the unmonitored thermal bath.
    arms = w/resistance
    hidden_to_bath = (1-sum(w))/resistance
    return np.diag(arms)-np.outer(arms,arms)/(sum(arms)+hidden_to_bath+tip_conductance)


def inversion(k, read):
    k1,k2 = k
    y1,y2 = (1/value for value in read)
    weight_sq = (1/k1-1/k2)/(y1-y2)
    return math.sqrt(weight_sq), weight_sq*y2-1/k2


def rounded(values):
    return [round(float(x),10) for x in values]


def calculate():
    w = np.array([.20,.35,.25])
    alpha = sum(w)
    k = [.5,2.]
    r_a, rc_a = 1.0,.833
    r_b, rc_b = 1.5,.333
    diagonal = np.diag(w) - np.outer(w,w)
    added_direct = (1/r_a-1/r_b)*diagonal
    assert min(added_direct.sum(1))>0 and max(added_direct[i,j] for i in range(3) for j in range(i))<0
    y0 = star_schur(w,r_a,0)
    np.testing.assert_allclose(y0,star_schur(w,r_b,0)+added_direct)
    sums = []
    for applied in k+[.125,4.,80.]:
        y_a = star_schur(w,r_a,1/(1/applied+rc_a))
        y_b = star_schur(w,r_b,1/(1/applied+rc_b))+added_direct
        np.testing.assert_allclose(y_a,y_b,atol=2e-15,rtol=0)
        delta = y_a-y0
        np.testing.assert_allclose(delta, np.outer(w,w)/(r_a+rc_a+1/applied),atol=2e-15,rtol=0)
        np.testing.assert_allclose(delta.sum(1)/delta.sum(),w/alpha,atol=3e-14)
        sums.append(float(delta.sum()))
    recovered = inversion(k,sums[:2])
    np.testing.assert_allclose(recovered,[alpha,r_a+rc_a],atol=5e-14)
    errors = [.99,1.01]
    corners = [inversion(k,[sums[0]*a,sums[1]*b]) for a,b in itertools.product(errors,repeat=2)]
    intervals = list(zip(np.min(corners,axis=0),np.max(corners,axis=0)))
    # A common fractional calibration error in k scales both the estimated squared
    # boundary weight (inversely) and total resistance (inversely).
    wrong_scale = 1.1
    shifted = inversion([wrong_scale*x for x in k],sums[:2])
    np.testing.assert_allclose(shifted,[alpha/math.sqrt(wrong_scale),(r_a+rc_a)/wrong_scale])
    contact_K_W = 8.33e5
    contact_radius_m = 50e-9
    return {"primary_contact_calibration":"https://doi.org/10.1088/0957-4484/27/32/325503",
            "measured_model_fitted_contact_K_W":contact_K_W,
            "conductance_at_that_contact_microW_per_K":round(1e6/contact_K_W,10),
            "area_specific_resistance_m2K_W":float(f"{contact_K_W*math.pi*contact_radius_m**2:.10g}"),
            "illustrative_network":{"w":rounded(w),"reference_bath_weight":round(1-alpha,10),
                "nominal_shunts_microW_K":k, "model_A_Rx_Rcontact_MK_W":[r_a,rc_a],
                "model_B_Rx_Rcontact_MK_W":[r_b,rc_b],
                "added_conductances_in_model_B_between_01_02_12_microW_K":
                    rounded(-added_direct[i,j] for i,j in [(0,1),(0,2),(1,2)]),
                "added_to_bath_in_model_B_microW_K":rounded(added_direct.sum(axis=1))},
            "S1_S2_microW_K":rounded(sums[:2]),
            "two_shunt_reconstruction_alpha_total_R_MK_W":rounded(recovered),
            "one_percent_scalar_measurement_boxes_fixed_k":
                {"alpha":rounded(intervals[0]),"total_R_MK_W":rounded(intervals[1])},
            "if_both_shunts_overestimated_by_10percent":rounded(shifted)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if raw!=path.read_bytes():
            raise SystemExit("2389 independent mismatch")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2389 independent PASS "+hashlib.sha256(raw).hexdigest()[:12])
