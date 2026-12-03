"""Recalculate round 1944 using only reported ratios and labelled finite examples."""
from pathlib import Path
import argparse
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent


def close(left, right):
    assert math.isclose(left, right, rel_tol=2e-12, abs_tol=2e-12), (left, right)


def tensor_counterexample(cu_w, ratio_w, cu_br, ratio_br, transverse):
    vectors = {
        'Cu': (1.0, 0.0), 'W': (cu_w, 0.0),
        'Al': (ratio_w, transverse),
        'Brass': (cu_br, cu_br * (ratio_br - ratio_w) / transverse),
    }

    def product(first, second):
        return sum(x * y for x, y in zip(vectors[first], vectors[second]))

    measured = [[product(p, s) for s in ('Cu', 'Al')] for p in ('W', 'Brass')]
    for row, strength, ratio in zip(measured, (cu_w, cu_br), (ratio_w, ratio_br)):
        close(row[0], strength)
        close(row[1] / row[0], ratio)
    # A third coordinate on the brass target is invisible to either moving source,
    # including their torques on the aluminium suspension bar.
    base_self = product('Brass', 'Brass')
    extra = .2
    for source in ('Cu', 'Al'):
        extended = sum(a*b for a,b in zip((*vectors['Brass'], extra), (*vectors[source], 0)))
        close(extended, product('Brass', source))
    return {'transverse': transverse, 'fit': measured, 'al_al': product('Al', 'Al'),
            'brass_brass_without_and_with_third_component': [base_self, base_self + extra**2]}


def harmonics(ratio, mass_ratio, template, alternative):
    output = []
    for m, shape in enumerate(template, 1):
        sign = (-1) ** m
        full = shape * (1 + sign * mass_ratio * ratio)
        other_shape = full / (1 + sign * mass_ratio * alternative)
        close(full, other_shape * (1 + sign * mass_ratio * alternative))
        recovered = sign * (full / shape - 1) / mass_ratio
        other = sign * (full / other_shape - 1) / mass_ratio
        close(recovered, ratio)
        close(other, alternative)
        output.append({'harmonic': 2*m, 'joint_trace': full,
                       'cu_alone_first': shape, 'cu_alone_second': other_shape,
                       'recovered_first': recovered, 'recovered_second': other})
    return output


def evaluate(src):
    w, b = src['tungsten'], src['brass']
    u, v = w['al_over_cu'], b['al_over_cu']
    a, c = w['cu_over_newton'], b['cu_over_newton']
    du = w['ratio_stat'] + w['ratio_sys']
    u_range = [u-du, u+du]
    v_range = [v-b['ratio_width'], v+b['ratio_width']]
    cross_range = [v_range[0]/u_range[1], v_range[1]/u_range[0]]
    assert cross_range[0] < 1 < cross_range[1]
    witness = src['illustrative']
    examples = [tensor_counterexample(a, u, c, v, t)
                for t in witness['gram_parameters']]
    matrix = [[a, a*u], [c, c*v]]
    determinant = matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]
    close(determinant, a*c*(v-u))
    for row_gain, column_gain in [((1.2, .7), (.9, 1.4)), ((1.3, 1.), (2., .2))]:
        transformed = [[row_gain[i]*g*column_gain[j] for j,g in enumerate(row)]
                       for i,row in enumerate(matrix)]
        (w_c,w_a),(b_c,b_a) = transformed
        close(b_a*w_c/(b_c*w_a), v/u)
    rank_one = [[a, a*u], [c, c*u]]
    assert v_range[0] <= rank_one[1][1]/c <= v_range[1]
    rot = src['rot_wash']
    return {'target_rows_W_brass_source_columns_Cu_Al': matrix,
            'conditional_determinant': determinant, 'cross_ratio': v/u,
            'working_intervals': {'w_ratio':u_range, 'brass_ratio':v_range,
                                  'cross_ratio':cross_range,
                                  'brass_minus_w_ratio':[v_range[0]-u_range[1],
                                                         v_range[1]-u_range[0]]},
            'rank_one_holdout_al_brass_over_newton': c*u,
            'rank_one_matrix_inside_marginal_budgets': rank_one,
            'equal_four_entries_different_al_al':examples,
            'illustrative_harmonics': harmonics(u, witness['mass_ratio_al_cu'],
                                                witness['template_multipoles'],
                                                witness['competing_ratio']),
            'independent_rot_wash_delta_over_nominal':
                [rot['delta_cm_s2']/rot['accel_cm_s2'],
                 rot['delta_width_cm_s2']/rot['accel_cm_s2']]}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(val) for key,val in value.items()}
    if isinstance(value, list):
        return [clean(val) for val in value]
    if isinstance(value, float):
        return float(format(value, '.13g'))
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    values = json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    results = clean(evaluate(values))
    serialized = json.dumps(results, ensure_ascii=False, indent=2) + '\n'
    destination = HERE/'results.json'
    if args.check:
        if json.loads(destination.read_text(encoding='utf-8')) != results:
            raise SystemExit('Mismatch in frozen results')
    else:
        destination.write_text(serialized, encoding='utf-8')
    print(hashlib.sha256(serialized.encode()).hexdigest()[:12])
