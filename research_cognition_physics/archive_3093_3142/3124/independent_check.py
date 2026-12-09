"""Finite effective range at a real narrow 6Li resonance, virial order two."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def thermal(x):
    scaled_erfc = math.exp(x*x)*math.erfc(x)
    delta_b = (1+scaled_erfc)/math.sqrt(2)
    integrator, weights = np.polynomial.legendre.leggauss(96)
    y = 6.0*(integrator+1)/x
    integral = 6.0/x*np.dot(weights, np.exp(-(x*y)**2)/(1+y*y))/math.pi
    assert abs(delta_b-math.sqrt(2)*(.5+integral)) < 1e-11
    trace = -x*(2*x*scaled_erfc-2/math.sqrt(math.pi))/math.sqrt(2)
    return {"delta_second_virial":delta_b, "normalized_energy_minus_3P_over_2":trace}


def results():
    radius = 35000*5.29177210544e-11
    li6_mass = 6.0151228874*1.66053906892e-27
    hbar = 6.62607015e-34/(2*math.pi)
    temperature = hbar*hbar/(li6_mass*radius*radius*1.380649e-23)
    return {"radius_um": radius*1e6, "design_T_nK":temperature*1e9,
            "initial_k2sigma_over_4pi": 1/2, "after_expansion_k2sigma_over_4pi": 1/(1+.5**2),
            "initial_thermal_x1":thermal(1.), "doubled_length_fixed_R_x2":thermal(2.),
            "background_k_times_a_bg_at_x1":62/35000}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    return float(format(value,".9g"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=rounded(results())
    path=ROOT/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == output
        print("3124 independent scattering, virial and thermal trace checked")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
