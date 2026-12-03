"""One common work projection versus an independently read static interior clock."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def integrate(fun, left, right, steps):
    assert steps % 2 == 0
    h = (right-left)/steps
    return h/3 * (fun(left) + fun(right) + math.fsum(
        (4 if i % 2 else 2)*fun(left+i*h) for i in range(1, steps)))


def propagate(q, steps):
    # Integrate the source equation, separately accumulating the gradient cost.
    state = (1., 0., 0.)
    h = 1/steps
    def rhs(t, x):
        u, slope, _ = x
        return (slope, q(t)*u**3, (1-t)*(slope/u**2)**2)
    def advance(a, k, dt):
        return tuple(x+dt*v for x, v in zip(a, k))
    for i in range(steps):
        t = i*h
        a = rhs(t, state)
        b = rhs(t+h/2, advance(state, a, h/2))
        c = rhs(t+h/2, advance(state, b, h/2))
        d = rhs(t+h, advance(state, c, h))
        state = tuple(old + h*(w+2*x+2*y+z)/6 for old,w,x,y,z in zip(state,a,b,c,d))
    return 1/state[0], state[2]


def result():
    cfg = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    baseline = json.loads((HERE/cfg['baseline_contract']).read_text(encoding='utf8'))
    mass = baseline['external_compactness']
    target = cfg['target_baseline_area_radius_over_R']
    edge, inner = math.sqrt(1-mass), math.sqrt(1-mass*target**2)
    dz = inner-edge
    scale = dz/mass
    def geom(t):
        z = edge + dz*t
        radius = math.sqrt((1-z*z)/mass)
        lapse = (3*edge-z)/2
        return radius, lapse
    def factor(t):
        radius, lapse = geom(t)
        return 1/(lapse*radius**3)
    def pattern(t):
        return (1-t)*factor(t)
    qscale = cfg['stress_amplitude']
    def source(t):
        return qscale*t*(1-t)
    qmax = cfg['uniform_q_ceiling']
    assert qmax >= qscale/4
    n = cfg['radial_steps']
    ideal = integrate(lambda t: (1-t)*source(t), 0, 1, n)
    v, grad = propagate(source, n)
    vhalf, _ = propagate(source, n//2)
    assert abs(v-vhalf)<2e-13 and abs(v*v - (1-2*ideal+6*grad))<1e-13
    # Direct work in baseline area radius. w is defined by q, not by the target clock.
    def physical_work(radius):
        z = math.sqrt(1-mass*radius**2)
        lapse = (3*edge-z)/2
        t = (z-edge)/dz
        f = radius/lapse
        w = source(t)*f**2*lapse**6/(4*math.pi*scale**2)
        return 4*math.pi*f**2*w*pattern(t)/(z*lapse)
    work = integrate(physical_work, target, 1, n)
    assert abs(ideal-scale*work)<5e-15
    b = cfg['bootstrap_radius']
    upper, lower = 1+b, 1-b
    assert qmax*upper**3/2 < b
    nonlinear_bound = qmax**2*upper**6/(2*lower**4)
    assert 0 < 6*grad < nonlinear_bound
    cells = cfg['linked_shell_count']
    receipt = 0.
    for i in range(cells):
        mid = (i+.5)/cells
        receipt += pattern(mid)*integrate(lambda t: source(t)/factor(t), i/cells, (i+1)/cells, 8)
    log_slope_bound = dz/(2*geom(1)[1]) + 3*inner*dz/(1-inner**2)
    geometry_error = qmax*(math.expm1(log_slope_bound/(2*cells)) + 1/(2*cells))
    assert abs(receipt-ideal) <= geometry_error
    tolerance = geometry_error + cfg['normalized_work_read_error']
    low = math.sqrt(1-2*(receipt+tolerance))
    high = math.sqrt(1-2*(receipt-tolerance)+nonlinear_bound)
    assert low < v < high < 1-cfg['independent_clock_ratio_error']
    # Same exact work as the isotropic sphere, with a strictly different held-out clock.
    amp = cfg['blind_profile_amplitude']
    aa, bb, cc = 2/5, 1-3*amp/35, 3*amp**2/70
    d = 2*cc/(bb+math.sqrt(bb**2-4*aa*cc))
    def null_profile(t):
        v = 1+(amp+d)*t**3-amp*t**4
        vp = 3*(amp+d)*t**2 - 4*amp*t**3
        vpp = 6*(amp+d)*t-12*amp*t**2
        return v, vp, 2*vp**2-v*vpp
    zero = integrate(lambda t: (1-t)*null_profile(t)[2], 0, 1, n*2)
    null_v, null_grad = propagate(lambda t: null_profile(t)[2], n)
    assert abs(zero)<5e-15 and abs(null_v-1-d)<1e-14
    assert abs(6*null_grad - (2*d+d*d))<1e-15
    # Global bounds on y=1/v, dy/dr, y'/r and y'', including the regular center.
    end = (1-edge)/dz
    dv = abs(amp+d)*end**3 + abs(amp)*end**4
    dtv = 3*abs(amp+d)*end**2 + 4*abs(amp)*end**3
    dttv = 6*abs(amp+d)*end + 12*abs(amp)*end**2
    tr = mass/(dz*edge)
    trr = mass/(dz*edge**3)
    y0 = dv/(1-dv)
    y1 = dtv*tr/(1-dv)**2
    y2 = (dttv*tr**2+dtv*trr)/(1-dv)**2 + 2*(dtv*tr)**2/(1-dv)**3
    assert y0<.001 and y1<.008 and y2<.056
    omission = cfg['core_omit_t_fraction']
    return {'round':2296,'D_over_R_squared':scale,'baseline_clock_at_target':geom(1)[1],
            'target_work_and_clock':{'ideal_I':ideal, 'common_work_derivative_c4R_over_G':work,
                'true_v_from_source_ode':v,'independent_clock_N':geom(1)[1]*v,
                'v_squared_nonlinear_residue':6*grad,'v_squared_residue_upper':nonlinear_bound,
                'same_meter_128_shell_I':receipt,'I_shell_error_bound':geometry_error,
                'guaranteed_v_range':[low,high], 'clock_headroom_after_error':1-high-cfg['independent_clock_ratio_error']},
            'identical_matched_work_pair':{'exact_I_both':0,'target_v_difference':d,
                'independent_ode_target_difference':null_v-1,'true_v_squared_residue':6*null_grad,
                'global_bounds_abs_y_minus_one_dy_over_r_and_ddy':[y0,y1,y2]},
            'center_mask':{'unprobed_t_fraction':omission,'I_error_bound_if_same_q_bound':qmax*omission**2/2}}


def tidy(x):
    if isinstance(x, float):
        return float(format(x,'.10g')) if x else 0.
    if isinstance(x, list):
        return [tidy(y) for y in x]
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    data = (json.dumps(tidy(result()),indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    out = HERE/'results.json'
    if args.check:
        if data!=out.read_bytes():
            raise SystemExit('2296 result mismatch')
    else:
        out.write_bytes(data)
    print('2296',hashlib.sha256(data).hexdigest()[:12])


if __name__=='__main__':
    main()

