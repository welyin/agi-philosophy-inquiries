"""BPS scalar charges, dyon-antidyon cross calibration and two Cartan directions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run(data):
    e, m, d = data["three_design_BPS_masses"]
    mixed = (d*d-e*e-m*m)/2
    gram = np.array([[e*e, mixed],[mixed,m*m]])
    area = math.sqrt(np.linalg.det(gram))
    v = math.sqrt(area/(4*math.pi))
    electric = (1,0)
    magnetic = (0,1)
    def mass(a):
        return math.sqrt(a @ gram @ np.asarray(a))
    def attraction(a,b):
        return (mass(a)*mass(b)-a@gram@np.asarray(b))/area
    points = {}
    for a in [electric,magnetic,(1,1), *data["held_out_charges"]]:
        ma = mass(a)
        points[str(tuple(a))] = {"BPS_mass":ma, "radial_source":ma/v}
    a,b = electric,magnetic
    k = attraction(a,b)
    kb = attraction(a,-np.array(b))
    for x in [a,b,(1,1), *data["held_out_charges"]]:
        for y in [a,b,(1,1), *data["held_out_charges"]]:
            det = x[0]*y[1]-x[1]*y[0]
            np.testing.assert_allclose(attraction(x,y)*attraction(x,-np.array(y)),det**2,atol=1e-12)
    alpha = np.array([1.,0.])
    beta = np.array([-.5, math.sqrt(3)/2])
    vec = data["rank_two_vev_root_coefficients"]@np.array([alpha,beta])
    unit = vec/np.linalg.norm(vec)
    g1,g2 = alpha @ unit,beta @ unit
    full = alpha@beta
    assert g1>0 and g2>0 and full<0
    return {"det_sqrt_mass_gram":area, "dilaton_decay_constant_in_mass_units":v,
            "masses_and_sources":points,"binding_of_1_2_relative_to_1_1_plus_0_1":d+m-mass((1,2)),
            "electric_monopole_attraction":k,"electric_antimonopole_attraction":kb,
            "single_force_predicts_conjugate":1/k,
            "rank_two":{"mass_ratio_beta_over_alpha":g2/g1,
                        "radial_scalar_charge_product_in_e2":g1*g2,
                        "other_scalar_charge_product_in_e2":full-g1*g2,
                        "all_scalar_charge_product_in_e2":full}}


def rounded(d):
    if isinstance(d,dict):
        return {k:rounded(v) for k,v in d.items()}
    return float(format(d,".10g"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    out=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    file=HERE/"results.json"
    if args.check:
        assert json.loads(file.read_text(encoding="utf-8"))==out
        print("3141 main OK")
    elif args.write:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        print(json.dumps(out,indent=2))
