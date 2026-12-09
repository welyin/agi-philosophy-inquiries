"""Two wrapped sheet families: connected mechanical work and release test."""
import argparse
import json
import math
from pathlib import Path


def profile(center, width, count, offset=0):
    # Integer positions in units of the smallest normal lattice step.
    step = width // count
    return [(sign * center + (2 * j + 1 - count) * step // 2 + offset, 1 / count)
            for sign in (-1, 1) for j in range(count)]


def green_form(left, right, sites, spacing):
    def green(n):
        distance = (n % sites) * spacing
        length = sites * spacing
        return length / 12 - distance * (1 - distance / length) / 2
    return sum(a * b * green(x - y) for x, a in left for y, b in right)


def gradient_form(left, right, spacing):
    # Fluxes on open consecutive links, with zero flux outside.
    def jumps(data):
        result = {}
        for x, w in data:
            result[x] = result.get(x, 0.0) + w
        return result
    da, db = jumps(left), jumps(right)
    sites = sorted(da.keys() | db.keys())
    flux_a = flux_b = energy = 0.0
    for start, end in zip(sites, sites[1:]):
        flux_a += da.get(start, 0.0)
        flux_b += db.get(start, 0.0)
        energy += spacing * (end - start) * flux_a * flux_b
    return energy


def difference(inner, outer):
    return inner + [(x, -w) for x, w in outer]


def tensor(rho_a, pressure_a, rho_b, pressure_b):
    trace_a = -rho_a + 2 * pressure_a
    trace_b = -rho_b + 2 * pressure_b
    return rho_a * rho_b + 2 * pressure_a * pressure_b - trace_a * trace_b / 2


def normal_form(rho, pressure, pitch_squared):
    golden = (1 + math.sqrt(5)) / 2
    norm2 = 1 + golden ** 2
    axes = []
    for s in (-1, 1):
        for t in (-1, 1):
            for x, y, z in [(0, s, t * golden), (s, t * golden, 0), (t * golden, 0, s)]:
                j = rho + pitch_squared * pressure * (x*x + y*y) / norm2
                axes.append(j*j)
    return sum(axes) / (2 * len(axes))  # stationary dust matches tensor(rho,0,rho,0).


def evaluate():
    sites, spacing, count, width = 6400, .005, 8, 80
    centers = {'inner': 400, 'outer': 1000}
    gravity, tension, dust = 1e-6, 1.0, .5
    rho, p = tension + dust, -tension
    gr = tensor(rho, p, rho, p)
    normal = normal_form(rho, p, 3)
    factor = -8 * math.pi * gravity
    configs = {}
    for shift in (0, 3):
        a = {k: profile(c, width, count) for k, c in centers.items()}
        b = {k: profile(c, width, count, shift) for k, c in centers.items()}
        if shift:
            assert not ({x for vals in a.values() for x, _ in vals}
                        & {x for vals in b.values() for x, _ in vals})
        da, db = difference(a['inner'], a['outer']), difference(b['inner'], b['outer'])
        geometry = gradient_form(da, db, spacing)
        closed = 2 * ((1000 - 400)*spacing - width*spacing*(1-1/count**2)/3
                      - shift*spacing/count)
        assert math.isclose(geometry, closed, abs_tol=1e-12)
        forms = {f'{i}_{j}': green_form(a[i], b[j], sites, spacing) for i in a for j in b}
        from_moves = forms['inner_inner'] + forms['outer_outer'] - forms['inner_outer'] - forms['outer_inner']
        assert math.isclose(geometry, from_moves, abs_tol=2e-12)
        configs[str(shift)] = {
            'offset_length':shift*spacing, 'green_each_pair': forms,
            'connected_green_length': geometry,
            'GR_connected_work_over_area': factor * gr * geometry,
            'GR_same_energy_dust_work_over_area': factor * (rho*rho/2) * geometry,
            'normal_x3_connected_work_over_area': factor * normal * geometry,
        }
    calibration = {'sigma_range': [.95,1.05], 'dust_range': [.45,.55]}
    qs = [tensor(s+d,-s,s+d,-s) for s in calibration['sigma_range'] for d in calibration['dust_range']]
    minimum_work = factor * max(qs) * configs['3']['connected_green_length']
    per_configuration_error = 2e-5
    normal_accel = -4*math.pi*gravity * gr / rho
    dust_accel = -4*math.pi*gravity * tensor(rho,p,1,0)
    time = 10
    assert gr < 0 < normal and minimum_work > 4*per_configuration_error
    return {'input': {'G':gravity, 'tension':tension, 'dust_energy_over_area':dust,
                      'transverse_length':30, 'normal_lattice_sites':sites, 'grid_spacing':spacing,
                      'stack_centers_grid':centers,'stack_width_grid':width,'sheets_per_stack':count,
                      'direction_design_k2_over_omega2':3, 'c':1},
            'source_forms': {'GR':gr, 'normal_x3':normal, 'dust_GR': rho*rho/2},
            'work_per_area':configs,
            'sensitivity': {**calibration,'GR_form_bounds':[min(qs), max(qs)],
                            'smallest_GR_work_per_area':minimum_work,
                            'per_configuration_absolute_error':per_configuration_error,
                            'remaining_sign_margin':minimum_work-4*per_configuration_error},
            'symmetric_plane_release':{'acceleration_test_membrane':normal_accel,
                 'acceleration_test_dust':dust_accel,'time':time,
                 'leading_relative_displacement':(normal_accel-dust_accel)*time*time/2}}


def rounded(item):
    if isinstance(item, float):
        return float(format(item, '.12g'))
    if isinstance(item, dict):
        return {k: rounded(v) for k, v in item.items()}
    if isinstance(item, list):
        return [rounded(v) for v in item]
    return item


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = Path(__file__).with_name('independent_results.json')
    current = rounded(evaluate())
    if args.check:
        if json.loads(path.read_text(encoding='utf8')) != current:
            raise SystemExit('independent results mismatch')
        print('3657 independent check passed')
    else:
        path.write_text(json.dumps(current, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
