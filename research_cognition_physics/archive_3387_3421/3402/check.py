"""Long-wave tensor and finite-momentum response from a common hopping law."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
AXES = "txyz"
PAIRS = list(itertools.combinations(range(4), 2))


def scaled_bessels(x):
    """Return exp(-x) I_0 and exp(-x) I_1 for nonnegative x."""
    small = x < 45
    angles = 2 * np.pi * np.arange(128) / 128
    cosine = np.cos(angles)
    weights = np.exp(x[small, None] * (cosine - 1))
    outputs = []
    for nu, angular in [(0, 1), (1, cosine)]:
        result = np.empty_like(x)
        result[small] = np.mean(weights * angular, axis=1)
        large_x = x[~small]
        term = np.ones_like(large_x)
        series = term.copy()
        for order in range(1, 11):
            term *= ((2*order-1)**2 - 4*nu**2) / (8 * order * large_x)
            series += term
        result[~small] = series / np.sqrt(2*np.pi*large_x)
        outputs.append(result)
    return outputs


def tensor(hops, degree):
    delta = 1 - 2*sum(hops)
    if min(hops) <= 0 or not 0 < delta < 1:
        raise ValueError("All four hops and the mass gap must be positive.")
    end = 48 / delta
    cuts = [0., 1.]
    while 2*cuts[-1] < end:
        cuts.append(2*cuts[-1])
    cuts.append(end)
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    left = np.array(cuts[:-1])[:, None]
    width = np.diff(cuts)[:, None]
    s = (left + width*(1+nodes)/2).ravel()
    base = (width*weights/2).ravel() * s*np.exp(-delta*s)/3
    ratios = []
    for hop in hops:
        b0, b1 = scaled_bessels(2*hop*s)
        base *= b0
        ratios.append(b1/b0)
    return {AXES[i]+AXES[j]: float(hops[i]*hops[j]*np.sum(base*ratios[i]*ratios[j]))
            for i,j in PAIRS}


def direct_response(hops, mu, nu, q, grid):
    """Use shifted four-momentum propagators, summing a time plane at a time."""
    nodes = 2*np.pi*np.arange(grid)/grid
    spatial = np.meshgrid(nodes,nodes,nodes,indexing="ij",sparse=True)
    total = 0.
    for time in nodes:
        p = (time, *spatial)
        center = 1.-sum(2*h*np.cos(pi) for h,pi in zip(hops,p))
        shifts = [center+2*hops[mu]*(np.cos(p[mu])-np.cos(p[mu]+sign*q/2))
                  for sign in (-1,1)]
        # (G_+-G_-)/hat q exactly; this form also works at q=0.
        difference = 2*hops[mu]*np.sin(p[mu])/(shifts[0]*shifts[1])
        total += np.sum((np.sin(p[nu])*difference)**2)
    return float(2*hops[nu]**2*total/grid**4)


def measurements(params):
    hops = params["hops_txyz"]
    beta = tensor(hops,32)
    second = tensor(hops,20)
    assert all(math.isclose(b,second[p],rel_tol=1e-10) for p,b in beta.items())
    direction = beta["xz"]/beta["yz"]
    scalar = hops[1]/hops[2]
    m = math.acosh(1+(1-2*sum(hops))/(2*hops[0]))
    speed = {"x_y_pol":beta["xy"]/beta["ty"], "x_z_pol":beta["xz"]/beta["tz"],
             "y_z_pol":beta["yz"]/beta["tz"]}
    direct = {}
    for grid in params["fourier_meshes"]:
        direct[str(grid)] = {str(float(q)): direct_response(hops,1,3,q,grid)
                             for q in params["held_out_wavenumbers"]}
    assert abs(direct[str(max(params["fourier_meshes"]))]["0.0"]/beta["xz"]-1)<5e-6
    trajectory = []
    for gap in params["gap_sequence"]:
        scaled = [v*(1-gap)/(2*sum(hops)) for v in hops]
        values = tensor(scaled,32)
        excess = values["xz"]/(scaled[1]*scaled[3])-values["yz"]/(scaled[2]*scaled[3])
        defect = (values["xz"]/values["yz"])/scalar-1
        trajectory.append({"delta":gap,"xz_beta":values["xz"],"double_ratio_minus_one":defect,
                           "normalized_stiffness_difference":excess,
                           "difference_times_log":defect*math.log(1/gap)})
    assert 1 < direction/scalar < scalar
    assert all(row["double_ratio_minus_one"]>0 for row in trajectory)
    return {"mass_in_time_steps":m,"beta_per_flavor":beta,
            "matter_squared_speed_x_over_y":scalar, "gauge_squared_speed_x_over_y_z_pol":direction,
            "unit_independent_double_ratio":direction/scalar,"squared_speeds":speed,
            "x_birefringence_speed_ratio_z_over_y":math.sqrt(speed["x_z_pol"]/speed["x_y_pol"]),
            "direct_transverse_xz_kernel_over_hat_q_squared":direct,
            "fixed_hop_ratios_towards_zero_gap":trajectory}


def check(actual,saved):
    if isinstance(actual,dict):
        return actual.keys()==saved.keys() and all(check(v,saved[k]) for k,v in actual.items())
    if isinstance(actual,list):
        return len(actual)==len(saved) and all(check(v,w) for v,w in zip(actual,saved))
    return math.isclose(actual,saved,rel_tol=2e-10,abs_tol=2e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    result=measurements(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    output=HERE/"results.json"
    if options.check:
        assert check(result,json.loads(output.read_text(encoding="utf8")))
        print("3402 stiffness tensor, finite-momentum response and approach to the gapless point verified.")
    else:
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
