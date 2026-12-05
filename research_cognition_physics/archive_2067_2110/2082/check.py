"""Thermal weighted certificate for the response of the same finite working material."""
import argparse
from decimal import Decimal as D, localcontext
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def solve_system(matrix, target):
    rows = [list(a) + [b] for a, b in zip(matrix, target)]
    count = len(rows)
    for col in range(count):
        pivot = max(range(col, count), key=lambda index: abs(rows[index][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        leading = rows[col][col]
        assert leading
        rows[col] = [value / leading for value in rows[col]]
        for index in range(count):
            if index != col:
                scale = rows[index][col]
                rows[index] = [x-scale*y for x,y in zip(rows[index],rows[col])]
    return [row[-1] for row in rows]


def dot(x, y):
    return sum(a*b for a,b in zip(x,y))


def frozen_table():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = json.loads((HERE.parent/'2077'/'inputs.json').read_bytes())
    g, t = D(cfg['singlet_gap']), D(cfg['hopping_over_gap'])
    assert D(str(old['hopping_in_gap_units'])) == t
    assert D(str(old['overlap_11_squared']))==D(cfg['overlap_squared'])
    s = D(cfg['overlap_squared']).sqrt()
    levels = [(-t,7),(t,7)]
    for eta in [-1,1]:
        gap = (g*g+4*t*t+eta*4*g*t*s).sqrt()
        levels.extend([((-g-gap)/2,1),((-g+gap)/2,1)])
    levels.sort()
    energies = [e for e,_ in levels]
    ranks = [r for _,r in levels]
    assert len(set(energies))==6 and sum(ranks)==18
    offset, pc = D(cfg['rest_energy_offset_over_gap']), D(cfg['impulse_times_c_over_gap'])
    recoil = lambda mass: pc**2 / ((mass*mass+pc*pc).sqrt()+mass)
    k0 = recoil(offset)
    unit = g*(1-offset/(offset*offset+pc*pc).sqrt())
    y = [(recoil(offset+e)-k0)/unit for e in energies]
    betas = [D(cfg['inverse_temperature_start'])+j*D(cfg['inverse_temperature_step'])
             for j in range(len(levels))]
    weights=[]
    for beta in betas:
        raw=[r*(-beta*e).exp() for e,r in levels]
        weights.append([v/sum(raw) for v in raw])
    ref = weights[cfg['witness_reference_index']]
    coeff = solve_system(zip(*weights),[w*a for w,a in zip(ref,y)])
    means = [dot(row,y) for row in weights]
    y2 = [a*a for a in y]
    m2 = dot(ref,y2)
    assert abs(m2-2*dot(coeff,means)+dot(ref,y2)) < D('1e-60')
    split = energies.index(D(cfg['degenerate_competitor_energy']))
    q = D(cfg['competing_normalized_shift'])
    variance_excess = ref[split]*2*q*q/ranks[split]
    upper = D(cfg['witness_second_moment_absolute_error'])+2*sum(map(abs,coeff))*D(cfg['witness_mean_absolute_error'])
    min_state = min(w/r for w,r in zip(ref,ranks))
    r_bin = min(abs(u-v) for j,u in enumerate(y) for v in y[:j])/2
    target_error = D('0.05')
    required = min_state * r_bin**2 * target_error**2/2
    assert 2*upper<variance_excess
    def fmt(number):
        return format(number, '.12f')
    return {'energy_over_g':list(map(fmt,energies)), 'ranks':ranks,
            'normalized_recoils':list(map(fmt,y)), 'reference_recoil_over_g':fmt(k0),
            'readout_unit_over_g':fmt(unit), 'inverse_temperatures':list(map(fmt,betas)),
            'means':list(map(fmt,means)), 'certificate_weights':list(map(fmt,coeff)),
            'second_moment_reference':fmt(m2), 'reference_beta':fmt(betas[cfg['witness_reference_index']]),
            'sum_absolute_weights':fmt(sum(map(abs,coeff))), 'error_bound_from_registered_moments':fmt(upper),
            'mean_preserving_competitor_excess':fmt(variance_excess),
            'smallest_reference_population_per_state':fmt(min_state),
            'bin_half_spacing_normalized':fmt(r_bin),
            'witness_upper_sufficient_for_0.05_partner_error':fmt(required)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    with localcontext() as ctx:
        ctx.prec=85
        data=json.dumps(frozen_table(),indent=2)
    path=HERE/'results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==json.loads(data)
    else:
        path.write_text(data+'\n',encoding='utf8')
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
