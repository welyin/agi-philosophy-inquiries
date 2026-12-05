"""Two light Klein-Gordon quanta from the calibrated pair of mass-matrix hypotheses."""
import argparse
import hashlib
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT_GRID = 10**25


def interval(x):
    if isinstance(x, (list, tuple)):
        return tuple(F(str(v)) for v in x)
    return F(str(x)), F(str(x))


def root(x):
    assert x >= 0
    u = math.isqrt(x.numerator * ROOT_GRID**2 // x.denominator)
    return F(u, ROOT_GRID), F(u+1, ROOT_GRID)


def outer(bounds, digits=9):
    scale = 10**digits
    return [math.floor(bounds[0]*scale)/scale, math.ceil(bounds[1]*scale)/scale]


def detuning(model, mass, momentum):
    if model == 'common_factor' and momentum == 0:
        return interval(0)
    omega = root(mass**2 + momentum**2)
    heavy = (2*mass, 2*mass) if model == 'common_factor' else root(mass**2+3)
    return 2*omega[0]-heavy[1], 2*omega[1]-heavy[0]


def square_window(model, m, p, duration, residual, pi_range):
    # Detuning decreases with mass for scaling and increases for the additive
    # mechanism on this finite menu. It increases with momentum in both cases.
    masses = m[::-1] if model == 'common_factor' else m
    assert p[1]**2 < 3*m[0]**2 + 12
    d = detuning(model, masses[0], p[0])[0], detuning(model, masses[1], p[1])[1]
    d = d[0]-residual, d[1]+residual
    z = [x*t/2 for x in d for t in duration]
    lower = 0 if min(z) <= 0 <= max(z) else min(abs(x) for x in z)
    upper = max(abs(x) for x in z)
    if upper < 1:
        # sin(z)/z >= 1-z^2/6 here.
        score = (1-upper**2/6)**2, F(1)
    else:
        # Near the first zero, |sin z| <= ||z|-pi|.
        assert lower > 2
        displacement = max(abs(lower-pi_range[1]), abs(upper-pi_range[0]))
        score = F(0), min(F(1), (displacement/lower)**2)
    record = dict(detuning_after_budget=outer(d), relative_weak_line_response=outer(score))
    return score, record


def evaluate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = HERE.parent/'../archive_1855_1892/1867'
    frozen = json.loads((old/'results.json').read_bytes())
    fresh = runpy.run_path(str(old/'check.py'))['run']()
    assert fresh['enclosed']['outer_mass'] == frozen['enclosed']['outer_mass']
    assert frozen['old_mass_squared_eigenvalues'] == [1, 4]
    assert list(frozen['unused_heavy_lines_with_budgets']['0'])[:2] == ['common_factor','common_additive_mass_squared']
    m = interval(frozen['enclosed']['outer_mass'])
    central = frozen['mass_benchmark']
    heavy = root(m[0]**2+3)[0], root(m[1]**2+3)[1]
    # Evaluate each correlated endpoint with its own directed rounding.
    release = root(m[1]**2+3)[0]-2*m[1], root(m[0]**2+3)[1]-2*m[0]
    p2 = 3*(1-m[1]**2)/4, 3*(1-m[0]**2)/4
    pstar = root(p2[0])[0], root(p2[1])[1]
    pi_range = interval(cfg['certified_pi_bracket'])
    width = pstar[0]/(16*pi_range[1]*heavy[1]**2), pstar[1]/(16*pi_range[0]*heavy[0]**2)
    delta = F(cfg['open_invariant_energy_half_width'])
    # Distribution-independent bounds in the selected true invariant-mass window.
    pa = F(0), root(m[1]*delta + delta**2/4)[1]
    pb = root(p2[0]-heavy[1]*delta/2+delta**2/4)[0], root(p2[1]+heavy[1]*delta/2+delta**2/4)[1]
    guard = F(cfg['momentum_read_error'])
    cut = F(cfg['cut_on_read_relative_momentum'])
    assert pa[1]+guard < cut < pb[0]-guard

    a = interval(cfg['first_axial_mode_momentum'])
    t = interval(cfg['pulse_duration'])
    e = F(cfg['additional_detuning_error'])
    ratio = 2*m[0]**2/(m[0]**2+a[1]**2), 2*m[1]**2/(m[1]**2+a[0]**2)
    rec = {}
    material_prob = F(cfg['allowed_abs_error_in_relative_response'])
    for model in ('common_factor', 'common_addition'):
        z, r0 = square_window(model, m, interval(0), t, e, pi_range)
        p, r1 = square_window(model, m, a, t, e, pi_range)
        tab = {'zero_mode':r0, 'axial_pair':r1}
        for label, tol in [('weak_response_fraction', F(0)), ('budgeted_finite_fraction', material_prob)]:
            lo = max(F(0),p[0]-tol)*ratio[0]
            hi = (p[1]+tol)*ratio[1]
            fraction = lo/(lo+z[1]+tol), hi/(hi+max(F(0),z[0]-tol))
            tab[label] = outer(fraction)
        rec[model] = tab
    assert rec['common_factor']['budgeted_finite_fraction'][1] < .021
    assert rec['common_addition']['budgeted_finite_fraction'][0] > .993
    literal_fixed_heavy = root(1-m[1]**2)[0], root(1-m[0]**2)[1]
    assert pstar[1] < literal_fixed_heavy[0]
    old_length = F(str(frozen['ruler_length']))
    old_length_err = F(str(json.loads((old/'inputs.json').read_bytes())['calibration']['independent_outer_axial_length_error']))
    out = dict(mass_light=outer(m,10), M_factor=outer((2*m[0],2*m[1])),
               M_add=outer(heavy), added_release=outer(release),
               added_rest_momentum=outer(pstar),
               historical_literal_fixed_M2_rest_momentum=outer(literal_fixed_heavy),
               added_width_over_constant_amplitude_squared=outer(width,12),
               central_add_mass=round(math.sqrt(central**2+3),12),
               central_add_momentum=round(math.sqrt(3*(1-central**2))/2,12),
               old_axis_first_momentum=outer((1/(old_length+old_length_err),1/(old_length-old_length_err))),
               exact_resonant_axis_period_over_2pi=outer((1/pstar[1],1/pstar[0])),
               selected_true_momenta_with_energy_budget={'factor_allowed':outer(pa), 'add_allowed':outer(pb)},
               new_axial_squared_matrix_element_over_zero=outer(ratio), finite_cell=rec)
    return out


if __name__ == '__main__':
    opt = argparse.ArgumentParser()
    opt.add_argument('--check', action='store_true')
    path = HERE/'results.json'
    data = (json.dumps(evaluate(), ensure_ascii=False,indent=2)+'\n').encode()
    if opt.parse_args().check:
        assert path.read_bytes() == data, 'frozen 2151 result differs'
    else:
        path.write_bytes(data)
    print('2151 '+hashlib.sha256(data).hexdigest()[:12])
