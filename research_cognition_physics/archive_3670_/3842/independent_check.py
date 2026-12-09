"""Bounds on the screened charge of a positive radial mass distribution."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def uniform_charge(x):
    """Average of sinh(x y)/(x y) in a sphere of unit radius."""
    return 3 * (x * math.cosh(x) - math.sinh(x)) / x**3


def shell_charge(x, squared_radius):
    z = x * math.sqrt(squared_radius)
    return math.sinh(z) / z if z else 1.


def switching_radii():
    powers = np.array([3., 5., 7.])
    signs = np.array([1., -1., 1.])
    r = np.array([.43, .76, .93])
    for _ in range(30):
        err = r[None, :]**powers[:, None] @ signs - .5
        if np.max(abs(err)) < 5e-15:
            break
        jac = powers[:, None] * r[None, :]**(powers[:, None]-1) * signs
        r -= np.linalg.solve(jac, err)
    assert 0 < r[0] < r[1] < r[2] < 1
    assert np.max(abs(r[None, :]**powers[:, None] @ signs - .5)) < 5e-15
    return r


def profile_factors(x, radii):
    base = uniform_charge(x)
    lower = (4/25 + (21/25)*shell_charge(x,5/7)) / base
    upper = (.7*shell_charge(x,3/7) + .3*shell_charge(x,1.)) / base
    # Start positive on the outermost shell.
    partial = [y**3 * uniform_charge(x*y) / base for y in radii]
    excursion = 1. - 2*(partial[0] - partial[1] + partial[2])
    y, w = leggauss(40)
    checkpoints = [0., *radii, 1.]
    parts = []
    for a,b in zip(checkpoints,checkpoints[1:]):
        v = (a+b)/2 + (b-a)*y/2
        parts.append((b-a)/2 * np.dot(w, 3*v*np.sinh(x*v)/x) / base)
    assert math.isclose(sum(parts),1,rel_tol=3e-13)
    assert abs(sum(p*s for p,s in zip(parts,[-1,1,-1,1])) - excursion) < 2e-13
    return lower,upper,excursion


def model(data):
    aft = json.loads((HERE/data["aalto_source"]).read_text(encoding="utf8"))
    src = aft["source_radius_m"]
    tst = aft["target_radius_m"]
    z = src+tst+aft["example_surface_gap_m"]
    amp = aft["drive_peak_m"]
    s = switching_radii()
    eps = data["density_fraction"]
    alpha = data["stanford_alpha95"]
    columns = []
    phase = np.cos(np.arange(512)*(2*np.pi/512))
    distance = z+amp*phase
    for lam_um, limit in zip(data["ranges_um"],alpha):
        lam = lam_um*1.e-6
        s_lo,s_hi,s_dev = profile_factors(src/lam,s)
        t_lo,t_hi,t_dev = profile_factors(tst/lam,s)
        q = uniform_charge(src/lam)*uniform_charge(tst/lam)
        amplitude = aft["G_nominal"]*aft["source_mass_kg"]*aft["target_mass_kg"]*q*limit
        yuk_force = amplitude * (1+distance/lam) * np.exp(-distance/lam)/distance**2
        harmonic = -2 * np.mean(phase*yuk_force)*1e18
        lo,hi = (1-eps*s_dev)*(1-eps*t_dev), (1+eps*s_dev)*(1+eps*t_dev)
        columns.append({
            "range_um":lam_um, "alpha_limit":limit,"uniform_yukawa_harmonic_aN":harmonic,
            "positive_measures_min_max_ratio":[s_lo*t_lo,s_hi*t_hi],
            "bounded_sphere_relative_sensitivity":[s_dev,t_dev],
            "bounded_profiles_min_max_ratio":[lo,hi],
            "bounded_profiles_harmonic_aN":[lo*harmonic,hi*harmonic],
            "bounded_full_width_aN":(hi-lo)*harmonic,
        })
    return {"switching_radii_divided_by_R":list(s),"bounds":columns}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(i,j) for i,j in zip(a,b))
    return math.isclose(float(a),float(b),rel_tol=2.e-10,abs_tol=1.e-24)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    opts = args.parse_args()
    inp = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    result = model(inp)
    out = HERE/"independent_results.json"
    if opts.check:
        assert equal(result,json.loads(out.read_text(encoding="utf8")))
        print("3842 screened radial charge and sharp bounds verified")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
