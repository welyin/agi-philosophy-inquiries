"""Transfer a charged-kaon dilepton spectrum between charged lepton masses."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def integrate(function, low, high, order):
    # Flatten the square-root threshold and endpoint before Gaussian integration.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    angle = math.pi * (nodes + 1) / 4
    z = low + (high - low) * np.sin(angle)**2
    jacobian = (high - low) * np.sin(2 * angle) * math.pi / 4
    return float(weights @ (jacobian * function(z)))


def calculate(data, order):
    m = data["masses"]
    a, b = [(1 + sign*m["pi"]/m["K"])**2 for sign in (-1, 1)]
    threshold = {name: 4*(m[name]/m["K"])**2 for name in ("e", "mu")}
    electron = data["electron"]
    low, high = data["prospective_bin"]

    def lepton(z, name):
        y = threshold[name]/z
        return np.sqrt(np.maximum(0, 1-y)) * (1+y/2)

    def ratio(z):
        return lepton(z, "mu") / lepton(z, "e")

    def weight(z, slope):
        return ((a-z)*(b-z))**1.5 * (1+slope*z)**2

    def transfer(slope):
        e = integrate(lambda z: weight(z,slope)*lepton(z,"e"), electron["z_min"], a, order)
        mu = integrate(lambda z: weight(z,slope)*lepton(z,"mu"), threshold["mu"], a, order)
        return mu/e

    slope = electron["slope"]
    full_factor = transfer(slope)
    forecast = full_factor * electron["partial_BR"]
    measured = data["held_out_muon"]["BR"]
    shifts = [transfer(slope + sign*electron["slope_width"])
              for sign in (-1,1)]
    extrema = [min(shifts)*(electron["partial_BR"]-electron["partial_BR_width"]),
               max(shifts)*(electron["partial_BR"]+electron["partial_BR_width"])]
    bound = [float(ratio(z)) for z in (low,high)]
    # Keep a public acceptance bit for a coherent two-bin test. Within each
    # pointer sector choose identical environmental states for the sharp bound.
    def public_visibility(r,s):
        return math.sqrt(r*s)+math.sqrt((1-r)*(1-s))

    pointer=np.sqrt(np.array([[bound[0],1-bound[0]],[bound[1],1-bound[1]]]))
    assert math.isclose(float(pointer[0]@pointer[1]),public_visibility(*bound))
    for profile in (lambda z: np.ones_like(z), lambda z: np.exp(11*z),
                    lambda z: (1-3*z)**2, lambda z: 1+np.sin(55*z)):
        rate = lambda z: weight(z,slope)*profile(z)*lepton(z,"e")
        reweighted = integrate(lambda z: rate(z)*ratio(z),low,high,order)/integrate(rate,low,high,order)
        assert bound[0] < reweighted < bound[1]
    # Explicitly contract the vector current in the on-shell and timelike cases.
    # K-rest kinematics: q along +z, metric (+---).
    def dot(x,y):
        return x[0]*y[0] - x[1:] @ y[1:]

    for z in [0., .25, .35]:
        q0 = (1-(m["pi"]/m["K"])**2+z)/2
        p = math.sqrt(q0*q0-z)
        q = np.array([q0,0.,0.,p])
        P = np.array([2.-q0,0.,0.,-p])
        H = z*P-dot(q,P)*q
        assert abs(dot(q,H)) < 1e-14 and np.allclose(H[1:3],0.)
        if z:
            eps0 = np.array([p,0.,0.,q0])/math.sqrt(z)
            assert abs(dot(H,eps0)) > 0.02
        else:
            np.testing.assert_allclose(H, -dot(q,P)*q)
    return {"mu_threshold_z": threshold["mu"], "endpoint_z": a,
            "mu_full_over_e_partial": full_factor, "mu_BR_in_1e-8": 1e8*forecast,
            "two_input_corner_range_in_1e-8": [1e8*x for x in extrema],
            "held_out_mu_BR_in_1e-8": 1e8*measured,
            "fractional_change_to_match_central": measured/forecast-1,
            "common_bin_sharp_ratio_interval": bound,
            "public_filter_visibility_between_bin_edges": public_visibility(*bound),
            "public_filter_visibility_below_threshold_vs_high": public_visibility(0,bound[1]),
            "constant_W_transfer_countermodel": transfer(0.)}


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(x) for x in obj]
    return round(float(obj),10)


if __name__ == "__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--check",action="store_true")
    verify=cmd.parse_args().check
    data=json.loads((HERE/"inputs.json").read_bytes())
    result=rounded(calculate(data,96))
    assert result == rounded(calculate(data,64))
    wire=(json.dumps(result,indent=2)+"\n").encode()
    out=HERE/"results.json"
    if verify:
        if json.loads(out.read_bytes()) != result:
            raise ValueError("1980 transfer fixture changed")
    else:
        out.write_bytes(wire)
    print("1980 primary",hashlib.sha256(wire).hexdigest()[:12])
