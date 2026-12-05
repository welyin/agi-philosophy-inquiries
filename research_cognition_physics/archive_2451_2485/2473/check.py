"""Finite-cylinder source-free continuation, rotating receiver challenge, and primary numbers."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def alias_bound(gm, a, clearance, count):
    q = a/clearance
    assert 0 < q < 1
    tail = q**(count-1) * (count-(count-1)*q) / (1-q)**2
    return 2*gm/clearance**2 * tail


def required_clearance(gm, a, count, tol):
    lo, hi = a, a*1000
    for _ in range(90):
        mi = (lo+hi)/2
        if alias_bound(gm, a, mi, count) > tol:
            lo = mi
        else:
            hi = mi
    return hi


def simpson(fn, start, end, n=512):
    h = (end-start)/n
    return h/3*(fn(start)+fn(end)+
                sum((4 if i % 2 else 2)*fn(start+i*h) for i in range(1,n)))


def run():
    x = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    g1, g2 = x['gradient_values_per_s2']
    sigmas = x['gradient_reported_errors_per_s2']
    d, a = x['spacing_m'], x['design_radius_m']
    gm = x['standard_G_m3_kg_s2'] * x['tungsten_alloy_kg']
    # Actual-side/cap flux test for an external axial point source, arbitrary units.
    def finite_cylinder(zs, span, radius):
        def field_r(z):
            return -radius / (radius**2+(zs-z)**2)**1.5
        def cap_mean(z):
            # 2/r^2 * (1-dz/sqrt(dz^2+r^2)), written without cancellation.
            dz = zs-z
            s = math.hypot(dz, radius)
            return 2/(s*(s+dz))
        radial = simpson(field_r,0,span)/span
        from_caps = -radius*(cap_mean(span)-cap_mean(0))/(2*span)
        assert abs(radial-from_caps) < 1e-11
        axial = ((zs-span)**-2-zs**-2)/span
        return [round(v,10) for v in (radial,from_caps,-radius*axial/2)]

    def alias(n, turn, azimuthal_order):
        return sum(math.cos(azimuthal_order*(2*math.pi*j/n+turn)) for j in range(n))/n
    angular = {str(m):[round(alias(6,0,m),9),round(alias(6,math.pi/6,m),9),
                       round(alias(12,0,m),9)] for m in [6,12]}
    assert angular == {'6':[1,-1,0],'12':[1,1,1]}
    keff, T = x['keff_approx_per_m'], x['pulse_spacing_s']
    return {
        'published_phase_meas_minus_sim_rad':round(x['phase_measured_rad']-x['phase_sim_rad'],7),
        'curvature_from_rounded_gradients_m_inv_s2':round((g2-g1)/d,12),
        'phase_from_rounded_keff_and_gradients_rad':round(keff*T*T*d*(g2-g1),8),
        'transverse_axis_gradient_s_inv2':[-g1/2,-g2/2],
        'transverse_gradient_reported_error_only':[s/2 for s in sigmas],
        'radial_mean_at_1cm_point_cap_approx_nm_s2':[round(-a*g*1e9/2,6) for g in [g1,g2]],
        'radial_nm_s2_errors_from_gradient_only':[round(a*s*1e9/2,6) for s in sigmas],
        'max_eligible_transverse_axial_field_hessian_for_one_reported_error_s2inv_minv':
            [round(2*d*s/a**2,10) for s in sigmas],
        'angular_means_6_then_rotated_6_then_12':angular,
        'tungsten_only_worst_alias_nm_s2_by_clearance_m_at_1cm': {
            str(R):[float(f'{alias_bound(gm,a,R,N)*1e9:.9g}') for N in [6,12]]
            for R in x['illustrative_source_clearances_m']},
        'min_tungsten_clearance_m_for_upper_channel_error_at_1cm':{
            str(N):round(required_clearance(gm,a,N,a*sigmas[1]/2),8) for N in [6,12]},
        'positive_point_source_test_side_exact_caps_and_axis_approx':finite_cylinder(1.3,.3,.2)
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    result = run()
    data = (json.dumps(result,indent=2)+'\n').encode('ascii')
    path = HERE/'results.json'
    if p.parse_args().check:
        assert json.loads(path.read_text(encoding='utf8')) == result
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
