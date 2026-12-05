"""Independent area, lapse and surface-gravity checks for a spherical scalar probe."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
POINTS, WEIGHTS = np.polynomial.legendre.leggauss(40)


def integrate(function, low, high):
    u = low + (high - low) * (POINTS + 1) / 2
    return float((high - low) * np.dot(WEIGHTS, function(u)) / 2)


def shell(ratio, c):
    h = 1.0
    radius = h * ratio
    u_shell = h / radius
    grav_radius = h + (1-c*c)*(radius-h)
    f_minus = 1-u_shell
    f_plus = 1-grav_radius/radius
    assert abs(f_plus-c*c*f_minus) < 1e-14
    density = (np.sqrt(f_minus)-np.sqrt(f_plus))/(4*np.pi*radius)
    def curvature_term(f):
        return (1+f)/(2*np.sqrt(f))
    pressure = (curvature_term(f_plus)-curvature_term(f_minus))/(8*np.pi*radius)
    assert density > 0 and pressure > 0
    def calc(ell):
        factor = ell*(ell+1)
        return integrate(lambda u: 1-grav_radius*u/h+factor,0,u_shell)/h + integrate(
            lambda u: c*(1-u+factor),u_shell,1)/h
    i0,i1 = calc(0),calc(1)
    deficit = 1-h*(i1-i0)/2
    assert abs(deficit-(1-c)*(1-1/ratio)) < 1e-14
    # The exterior clock bound is sharp immediately inside the shell.
    assert abs(deficit / (1-u_shell) - (1-c)) < 1e-10
    return dict(shell_radius=radius, exterior_grav_radius=grav_radius,
                surface_density=density, tangential_pressure=pressure,
                first_trace_s=i0,first_trace_p=i1,
                trace_area_deficit=deficit, horizon_kappa=c/(2*h),
                maximum_s_clock_shift_at_r2h=min(1.0,deficit/(1-1/2)))


def run():
    def g(u):
        return 1-0.4*u**2*(6-20*u+15*u*u)
    extrema = [0.,1.,*np.roots([60,-60,12])]
    assert min(g(u) for u in extrema) > 0
    raw = []
    for ell in [0,1,2,5]:
        actual = integrate(lambda u: g(u)*(1-u+ell*(ell+1)),0,1)
        expected = 0.5+ell*(ell+1)
        assert abs(actual-expected)<1e-12
        raw.append(actual)
    assert np.isclose(g(1)/2,0.3)
    def fmt(item):
        if isinstance(item,dict):
            return {k:fmt(v) for k,v in item.items()}
        if isinstance(item,list):
            return [fmt(v) for v in item]
        return float(f'{item:.9g}')
    return fmt(dict(radial_nec_shells=[shell(r,0.6) for r in [1.1,1.01,1.0001]],
                    same_first_traces_without_sign=dict(
                        multipoles=[0,1,2,5], traces=raw, geometrical_area=4*np.pi,
                        baseline_kappa=0.5, competing_kappa=g(1)/2)))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    options=parser.parse_args()
    res=run()
    serialized=json.dumps(res,indent=2,ensure_ascii=False)+'\n'
    target=BASE/'independent_results.json'
    if options.check:
        assert res == json.loads(target.read_text(encoding='utf-8'))
    else:
        target.write_text(serialized,encoding='utf-8')
    print('2582 independent',hashlib.sha256(serialized.encode()).hexdigest()[:12])
