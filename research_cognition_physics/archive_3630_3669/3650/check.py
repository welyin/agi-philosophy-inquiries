import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

from importlib.util import module_from_spec, spec_from_file_location
from math import erfc, factorial, sqrt

# Reuse the signed Hermite-weight integration of linearly interpolated scan data.
spec = spec_from_file_location("force_scan", HERE.parent/"3649"/"independent_check.py")
scan_tools = module_from_spec(spec)
spec.loader.exec_module(scan_tools)


def direct(s, d, n, cfg, nodes=96):
    q, weights = np.polynomial.hermite.hermgauss(nodes)
    z = q*np.sqrt(2)
    y = np.asarray(d)[..., None]+s*z
    a, b = cfg["force_couplings"]
    b0, b1, b2 = cfg["kinetic_couplings"]
    k, l, m, j = cfg["frequencies"]
    local_force = a*np.cos(k*y)+b*np.sin(l*y)
    inverse_mass_force = b0+b1*np.cos(m*y)+b2*np.sin(j*y)
    he = scan_tools.hermite(n,z)
    # Integrating the two derivatives of the oscillator wavefunctions by parts.
    kinetic = z*z*he
    if n:
        kinetic -= 2*n*z*scan_tools.hermite(n-1,z)
    return ((local_force*he+inverse_mass_force*kinetic/(4*s*s))@weights
            /sqrt(np.pi*factorial(n)))


def smoothed_scan(s, target, center, n, grid, scan, cfg):
    width = sqrt(target**2-s**2)
    z = (grid-center)/width
    reading = scan_tools.predict(n,z,scan,target/width)
    vmax = 1/(4*s*s)
    f_bound = sum(abs(k) for k in cfg["force_couplings"])
    b_bound = sum(abs(k) for k in cfg["kinetic_couplings"])
    curvature = (sqrt(2)*f_bound+sqrt(26)*vmax*b_bound)/s**2
    tails = (erfc(-z[0]/sqrt(2))+erfc(z[-1]/sqrt(2)))/2
    uncertainty = (target/width)**n*(cfg["error"]+curvature*(grid[1]-grid[0])**2/8
                                      +(f_bound+vmax*b_bound)*sqrt(tails))
    return reading, uncertainty


def compute(cfg):
    s1,s2,s3 = cfg["widths"]
    v1,v2,v3 = [1/(4*s*s) for s in (s1,s2,s3)]
    grid = np.linspace(-cfg["grid_half"],cfg["grid_half"],cfg["cells"]+1)
    scans = []
    for i,s in enumerate([s1,s2]):
        read = direct(s,grid,0,cfg)
        read += cfg["error"]*np.cos(grid*(1.7+i))
        scans.append(read)
    coeff1 = (v2-v3)/(v2-v1)
    rows = []
    for center in cfg["centers"]:
        moments = [[smoothed_scan(s,s3,center,n,grid,read,cfg) for n in cfg["orders"]]
                   for s,read in zip([s1,s2],scans)]
        for n in cfg["orders"]:
            r1,u1 = moments[0][n]
            r2,u2 = moments[1][n]
            pred = coeff1*r1+(1-coeff1)*r2
            unc = abs(coeff1)*u1+abs(1-coeff1)*u2
            if n>=2:
                a1,e1 = moments[0][n-2]
                a2,e2 = moments[1][n-2]
                coeff = v3*sqrt(n*(n-1))/(v2-v1)
                pred -= coeff*(a2-a1)
                unc += abs(coeff)*(e2+e1)
            ref = direct(s3,center,n,cfg)
            ref_alt = direct(s3,center,n,cfg,128)
            assert abs(ref_alt-ref)<1e-11
            assert abs(pred-ref) <= unc
            rows.append(dict(center=center,n=n,from_two_scans=pred,direct=ref,
                             certified_radius=unc,abs_error=abs(pred-ref),
                             single_scan_position_only=r1))
    lam = cfg["quartic_coefficient"]
    quartic = [lam*(3*v*v-3*(v1+v2)*v+3*v1*v2) for v in [v1,v2,v3]]
    shift = lam*3*sqrt(2)*v3*(v1+v2-2*v3)
    np.testing.assert_allclose(quartic[:2],[0,0],atol=1e-12)
    return dict(rows=rows,quadratic_profile_weights=[coeff1,1-coeff1],variance=[v1,v2,v3],
                extra_fourth_order_ground_signals=quartic,extra_fourth_order_02=shift)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
