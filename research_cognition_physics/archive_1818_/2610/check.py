"""Finite spherical radiation shells in regular static TOV solutions.
Uses only the Python standard library. End accelerations are computed from
the pressure/mass equation, independently of the sampled volume integrals.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PI = math.pi


def advance(y, k, dt):
    return [a + dt*b for a, b in zip(y, k)]


def local_geometry(r, mass, logn, rho, lam):
    f = 1 - 2*mass/r - lam*r*r/3
    if f <= 0 or rho <= 0:
        raise ValueError("outside the positive static fluid patch")
    grad = (mass/(r*r) + 4*PI*r*rho/3 - lam*r/3)/f
    lapse = math.exp(logn)
    shell_volume = 4*PI*r*r/math.sqrt(f)
    return f, grad, lapse, shell_volume


def integrate(cfg, lam, steps):
    r = cfg["center_start"]
    rho0 = cfg["central_density"]
    curvature = (8*PI*rho0-lam)/3
    logn = curvature*r*r/2
    # Regular-center Taylor data (mass through r^5). The interior to start
    # is never used in a reported shell integral; an extra start is checked.
    mass = 4*PI*rho0*(r**3/3 - 2*curvature*r**5/5)
    y = [mass, logn, rho0*math.exp(-4*logn), 0., 0., 0.]
    edges = []

    def rhs(radius, state):
        m, u, density = state[:3]
        _, up, lapse, volume = local_geometry(radius, m, u, density, lam)
        # Matter conservation is integrated directly, not imposed as rho=n^-4.
        return [4*PI*radius*radius*density, up, -4*density*up,
                volume/lapse**3, volume*lapse,
                volume*(4/3)*cfg.get('radiation_constant',rho0)**0.25*density**0.75]

    for target in cfg["radii"]:
        r_start = r
        dr = (target-r_start)/steps
        for i in range(steps):
            r = r_start+i*dr
            k1 = rhs(r, y)
            k2 = rhs(r+dr/2, advance(y,k1,dr/2))
            k3 = rhs(r+dr/2, advance(y,k2,dr/2))
            k4 = rhs(r+dr, advance(y,k3,dr))
            y = [a + dr*(b+2*c+2*d+e)/6
                 for a,b,c,d,e in zip(y,k1,k2,k3,k4)]
        r = target
        m, u, density, xint, yint, sint = y
        f, grad, lapse, _ = local_geometry(r, m, u, density, lam)
        acc = math.sqrt(f)*grad
        edges.append(dict(r=r, lapse=lapse, f=f, static_signed_acceleration=acc,
                          r_squared_N_a=r*r*lapse*acc, integral_X=xint,
                          integral_Y=yint, fluid_entropy=sint,
                          Tolman_density=density*lapse**4))
    rings = []
    for left, right in zip(edges, edges[1:]):
        def inc(key):
            return right[key]-left[key]
        X, Y, D, S = [inc(k) for k in
                      ("integral_X","integral_Y","r_squared_N_a","fluid_entropy")]
        rings.append(dict(X=X, Y=Y, D=D, S=S, x=X/Y, d=D/Y))
    return edges, rings


def predict(rows, ux, ud):
    a,b,c = rows
    delta = b['x']-a['x']
    w = (c['x']-a['x'])/delta
    slope = (b['d']-a['d'])/delta
    intercept = a['d']-slope*a['x']
    d_target = (1-w)*a['d']+w*b['d']
    l1 = abs(1-w)+abs(w)
    spectral_upper = (abs(b['d']-a['d'])+2*ud)/(abs(delta)-2*ux)
    residual_max = (1+l1)*(ud+spectral_upper*ux)
    x1,x2=a['x'],b['x']
    norm_inf=max(1+abs(x1),1+abs(x2))
    inv_norm=max(2,abs(x1)+abs(x2))/abs(delta)
    return dict(slope=slope, intercept=intercept, normalized_third_prediction=d_target,
                D_third_prediction=c['Y']*d_target, weight_first=1-w, weight_second=w,
                scaled_matrix_cond_inf=norm_inf*inv_norm, calibration_gain=l1,
                maximum_slope_with_bounded_errors=spectral_upper,
                three_readouts_residual_tolerance=residual_max,
                third_prediction_error_without_target_readout_error=residual_max-ud,
                no_vacuum_first_calibrated_second_residual=b['d']-a['d']*x2/x1)


def kinematic_counterexample():
    """Keep two volume moments; alter the independently withheld acceleration."""
    count, eps = 4000, 0.01
    grid = []
    for i in range(count+1):
        t = i/count
        weight = 1 if i in (0,count) else 4 if i % 2 else 2
        volume = 4*PI*(1+t)**2*weight/(3*count)
        def bump(center):
            x = (t-center)/0.07
            return math.exp(1-1/(1-x*x)) if abs(x)<1 else 0.
        edge = 0. if i==0 else (t-1)*math.exp(1-1/t)
        grid.append((volume,1+0.7*t,edge,bump(0.24),bump(0.69)))
    a = b = 0.
    for _iteration in range(6):
        fx = fy = xa = xb = ya = yb = 0.
        for vol,base,h,u,v in grid:
            lapse = base+eps*h+a*u+b*v
            fx += vol*(lapse**(-3)-base**(-3))
            fy += vol*(lapse-base)
            xa -= 3*vol*u/lapse**4
            xb -= 3*vol*v/lapse**4
            ya += vol*u
            yb += vol*v
        det = xa*yb-xb*ya
        a += (-fx*yb+xb*fy)/det
        b += (fx*ya-xa*fy)/det
    assert abs(fx)+abs(fy)<1e-11
    return dict(model="kinematic only, not a TOV solution", endpoint_K_change=4*eps,
                first_compensator=a, second_compensator=b, endpoint_slope_change=eps,
                maximum_quadrature_residual=max(abs(fx),abs(fy)))



def canonical(x):
    if isinstance(x, dict):
        return {k:canonical(v) for k,v in x.items()}
    if isinstance(x, list):
        return [canonical(v) for v in x]
    if isinstance(x, float):
        return round(x, 9)
    return x


def run():
    cfg = json.loads((HERE/'inputs.json').read_text(encoding='utf-8-sig'))
    out=[]
    u = cfg['example_absolute_bounded_errors']
    for lam in cfg["cosmological_constants"]:
        trials = [integrate(cfg,lam,n) for n in cfg["rk4_steps_per_interval"]]
        fine_edges, fine = trials[-1]
        shifted_cfg = dict(cfg,center_start=cfg['center_start']/2)
        _, inner = integrate(shifted_cfg,lam,cfg["rk4_steps_per_interval"][-1])
        checks = []
        for _, other in trials[:-1]:
            checks.append(max(abs(a['D']-b['D']) for a,b in zip(fine,other)))
        start_sensitivity = max(abs(a['D']-b['D']) for a,b in zip(fine,inner))
        tolman = max(abs(e['Tolman_density']-cfg['central_density']) for e in fine_edges)
        fit = predict(fine,u['x'],u['d'])
        eq_res = max(abs(r['D']-2*cfg['central_density']*r['X']+lam*r['Y']/(4*PI)) for r in fine)
        entropy_res = max(abs(r['D']+lam*r['Y']/(4*PI)-1.5*r['S']) for r in fine)
        assert max(checks+[start_sensitivity,tolman,eq_res,entropy_res]) < 1e-8
        assert abs(fit['D_third_prediction']-fine[-1]['D']) < 1e-8
        out.append(dict(Lambda=lam,regular_TOV=True,edge_readings=[
            {k:v for k,v in e.items() if k not in ('integral_X','integral_Y','fluid_entropy')}
            for e in fine_edges],rings=[dict(X_integral=r['X'], Y_integral=r['Y'],
                D_surface=r['D'], S_fluid=r['S'], x_normalized=r['x'], d_normalized=r['d'])
                for r in fine],calibration=fit,
            pure_radiation_two_ring_ratio=fine[0]['X']/fine[1]['X'],
            observed_D1_over_D2=fine[0]['D']/fine[1]['D'],
            numerical_diagnostics={"max_D_shift_with_halved_start":start_sensitivity,
                "max_D_shifts_at_two_coarser_meshes":checks,"max_Tolman_identity_error":tolman,
                "max_complete_source_residual":eq_res,"max_local_entropy_residual":entropy_res}))
    # A second static preparation has the same species and vacuum environment.
    # Only the reference-thermometer ratio and its own measured shell weights
    # are supplied to the prediction. Keep all three new accelerations out.
    ratio = cfg['second_center_temperature_ratio']
    new_cfg = dict(cfg,central_density=cfg['central_density']*ratio**4,
                   radiation_constant=cfg['central_density'])
    first = out[-1]['calibration']
    _, rows = integrate(new_cfg,out[-1]['Lambda'],cfg['rk4_steps_per_interval'][-1])
    predicted = [first['slope']*ratio**4*r['X']+first['intercept']*r['Y'] for r in rows]
    assert max(abs(d-r['D']) for d,r in zip(predicted,rows))<1e-8
    assert max(abs(r['D']-first['intercept']*r['Y']-1.5*ratio*r['S']) for r in rows)<1e-8
    weak = cfg['weak_redshift_example']
    return canonical({"round":2610, "TOV_model_only":True, "solutions":out, "kinematic_counterexample":kinematic_counterexample(),
        "same_species_second_preparation":{"central_temperature_ratio":ratio,
            "calibrated_on_first_preparation_only":True,
            "all_D_predictions":predicted,"independently_computed_all_D":[r['D'] for r in rows],
            "shell_weights_X_Y":[[r['X'],r['Y']] for r in rows]},
        "weak_case_positive_resolvable_gap":abs(weak['x1']-weak['x2'])>2*weak['uncertainty_each']})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=run()
    body=json.dumps(results,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8"))!=results:
            raise SystemExit("2610 primary reference differs")
    else:
        path.write_text(body,encoding="utf8")
    print("2610 primary",hashlib.sha256(body.encode()).hexdigest()[:12])
