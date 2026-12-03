"""A continuous hidden joint receipt, a total calorimeter and one-sided leakage."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def exact(x):
    return {"fraction":str(x),"decimal":round(float(x),12)}


def run():
    double, plus, minus = F(1,2), F(1,4), F(1,4)
    assert double+plus+minus == 1
    arm = double+plus
    R, d, w = F(3,5), F(3,10), F(3,4000)
    factor = 2*w*w/(R*R+d*d)**2
    x, weights = np.polynomial.legendre.leggauss(12)
    x, weights = (x+1)/2, weights/2
    # Held-out marked quarters each look uniform, independently of their hidden partner.
    for n in range(9):
        assert abs(weights @ x**n-weights @ (1-x)**n)<2e-14
    observed_both_product = double/4
    models = {}
    for label, y, missed_product in (("same",x,F(1,3)),("opposite",1-x,F(1,6))):
        mu = observed_both_product+(1-double)*missed_product
        S2 = 2*F(1,3)+2*mu
        independent_joint_second = float(2*F(1,3)+F(1,2))
        observed_S2 = (float(double)*independent_joint_second+
                       float(1-double)*(weights @ (x+y)**2))
        assert abs(weights @ (x*y)-float(missed_product))<2e-14
        assert abs(observed_S2-float(S2))<2e-14
        assert mu == (S2-2*F(1,3))/2
        models[label]=dict(true_product=exact(mu), true_combined_second=exact(S2))
    gap = (1-double)*(F(1,3)-F(1,6))
    epsilon, second_moment_meter_error = F(1,50), F(1,100)
    leakage = 4*epsilon-epsilon**2
    gap_after_losses = 2*gap-leakage-2*second_moment_meter_error
    assert gap_after_losses>0
    return dict(round=2463, model="model numbers, two uniform physical doses in [0,1]",
                flags={"11":float(double),"10":float(plus),"01":float(minus),"00":0},
                marginal_heat_first=exact(arm/2),marginal_heat_second=exact(arm/3),
                joint_heat_product=exact(observed_both_product),
                product_inferred_under_independent_double_flag=exact(observed_both_product/double),
                strict_models=models, true_product_gap=exact(gap), area_coefficient=exact(factor),
                free_area_uncertainty_width=exact(gap*factor),
                combined_meter=dict(combined_second_gap=exact(2*gap), mean_unseen_allowance=float(epsilon),
                    absolute_meter_error_each=float(second_moment_meter_error),
                    one_sided_loss_bound=exact(leakage), guaranteed_separation=exact(gap_after_losses),
                    strict_mean_leak_threshold_if_no_meter_error=round(2-math.sqrt(4-float(2*gap)),12)))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    file = Path(__file__).with_name("independent_results.json")
    raw = (json.dumps(result,indent=2)+"\n").encode()
    if args.check:
        assert result == json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
