"""Translate the terminal ray of a fixed scalar pulse, keeping its physical input intact."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def pulse(u):
    x = u+2
    if not 0 < x < 1:
        return 0.,0.
    product = x*(1-x)
    f = math.exp(1-0.25/product)
    return f, f*(1-2*x)/(4*product**2)

def derivative(u, state):
    r, v, eta = state[:3]
    f, df = pulse(u)
    field = r*r*df*df
    modular = r*r*(r*df+v*f)**2
    # Integrate backwards from the known future data.
    return np.array([v,-r*df**2/36000,1/r**2,-field,u*field,-modular,eta*modular,-v*v,u*v*v])

def moments(steps):
    state = np.zeros(9)
    state[0],state[2] = 1.,-1.
    du = -1/steps
    for i in range(steps):
        u = -1+i*du
        a = derivative(u,state)
        b = derivative(u+du/2,state+du*a/2)
        c = derivative(u+du/2,state+du*b/2)
        d = derivative(u+du,state+du*c)
        state += du*(a+2*b+2*c+d)/6
    r, v, _, flux, base, mod_flux, mod_base, v2, moment_v2 = state
    geom_base = 18000*(4*r*v+2*moment_v2-(1-r*r))
    geom_slope = 36000*(r*v+v2)
    return np.array([[base,flux],[geom_base,geom_slope],[mod_base,mod_flux]])

def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    flags = json.loads((HERE/cfg["old_hot_flags"]).read_text(encoding="utf8"))["cases"]
    affine = moments(cfg["grid"])
    np.testing.assert_allclose(affine,moments(cfg["grid"]//2),rtol=2e-8)
    np.testing.assert_allclose(affine[0],affine[1],rtol=2e-9)
    low = 4*Fraction(499,500)**2
    sqrt_relative = Fraction(1,500)+Fraction(1,1000)/(2*Fraction(499,500))
    flux_relative = 2*sqrt_relative+sqrt_relative**2
    historical = Fraction(591628623,124500500000)
    assert flux_relative < Fraction(502,100000)
    records = [affine @ [1.,h] for h in cfg["terminal_positions"]]
    p = [item["flag"] for item in flags]
    error = (cfg["calibration_error"] + cfg["other_source_error"]
             + cfg["noise_radii"]*cfg["noise_sigma"] + cfg["rounding_step"]/2)
    delta = cfg["flag_probability_absolute_error"]
    # delta for calibrated/routing error and separately for finite-sample frequency per population.
    separation = (abs(p[0]-p[1])-4*delta)*float(low)-2*error
    assert separation > .097
    heldout = affine @ [1.,.5]
    np.testing.assert_allclose(heldout,(records[0]+records[1])/2)
    return {"base_and_shift_per_unit_B_Y_M":affine.tolist(), "three_endpoint_readings":[v.tolist() for v in records],
            "expectations_from_thermal_histories":[(affine @ [1.,prob]).tolist() for prob in p],
            "field_flux_lower":float(low), "modular_slope_relative_error_upper":float(flux_relative),
            "max_ratio_error_one_menu_with_two_readout_errors":max(float(historical),float(flux_relative))+2*error/float(low),
            "source_separation_with_two_history_sampling_and_calibration":separation,
            "two_history_hoeffding_failure_at_billion":4*math.exp(-2*10**9*delta**2)}

if __name__ == "__main__":
    par=argparse.ArgumentParser()
    par.add_argument("--write",action="store_true")
    out=HERE/"results.json"
    data=run()
    if par.parse_args().write:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        previous=json.loads(out.read_text(encoding="utf8"))
        for key,value in data.items():
            np.testing.assert_allclose(value,previous[key],rtol=2e-9,atol=2e-10)
    print("2802: both translated and held-out cuts, original scalar and paid thermal selector")
