"""Two true heat receipts interleaved with a real emitter and its inverse."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path


TOP, RATIO, HOP = 32, F(4, 5), F(3, 4)
LOW = {6*b + l for b in range(5) for l in range(3)}
HIGH = {v + 3 for v in LOW}


def distribution(top):
    weights = [RATIO**n for n in range(top + 1)]
    return [v / sum(weights) for v in weights]


def atom_contact(level, parent, gap):
    if parent and level + gap <= TOP:
        return level + gap, False
    if not parent and level >= gap:
        return level - gap, True
    return level, parent


def two_clicks(h, gap, reverse, clone=None):
    """Simulate just the two-click leaf. Return its final state, else None."""
    sequence = ('atom', 'down', 'atom', 'down') if reverse else ('up', 'atom', 'up', 'atom')
    parent = True
    for op in sequence:
        if op == 'atom':
            if clone is None:
                h, parent = atom_contact(h, parent, gap)
            else:
                clone, parent = atom_contact(clone, parent, gap)
        elif op == 'up' and h in LOW:
            h += 3
        elif op == 'down' and h in HIGH:
            h -= 3
        else:
            return None
    return h if parent else None


def printed(p):
    return round(float(p), 11)


def run():
    prob = distribution(TOP)
    work = distribution(20)
    fwd = {h: two_clicks(h, 8, False) for h in range(33)}
    pairs = [(h, final) for h, final in fwd.items() if final is not None]
    assert pairs == [(h, h+6) for h in (1, 2, 7, 8, 13, 14)]
    back = [(h, two_clicks(h, 8, True)) for h in range(33)]
    assert [(a, b) for b, a in back if a is not None] == pairs
    for h in range(33):
        for reverse in (False, True):
            assert two_clicks(h, 6, reverse) is None
            assert all(two_clicks(h, 8, reverse, clone=i) is None for i in range(33))
    pf = HOP**2 * sum(prob[h] for h, j in pairs)
    pr = HOP**2 * sum(prob[j] for h, j in pairs)
    assert pr/pf == RATIO**6
    bump = [int(6 <= h <= 11) for h in range(33)]
    assert all(bump[h+3] == bump[h] for h in LOW)
    shifted = sum(prob[h]*(bump[j]-bump[h]) for h, j in pairs) / sum(prob[h] for h, j in pairs)
    reverse_shifted = sum(prob[j]*(bump[h]-bump[j]) for h, j in pairs)/sum(prob[j] for h, j in pairs)
    x = RATIO**6
    assert shifted == (1-x)/(1+x+x*x) == -reverse_shifted
    # This particular example uses three fresh independent roots, j=0 each with prob. 1/2.
    roots_rotors = F(1, 3)**3 * F(1, 2)**3
    supply_f = roots_rotors * sum(work[7:])**2 * sum(work[6:]) * sum(prob[:27])**2
    supply_r = roots_rotors * sum(work[6:])**3 * sum(prob[:25])**2
    return {'round': 2239, 'condition': 'Known-role calibration, two independently loaded probes, same 33-bin source; no initial heat read',
            'initial_final_heat_indices_given_two_positive_receipts': pairs,
            'per_ready_trial_two_positive_with_emitter_8': printed(pf),
            'per_ready_trial_two_negative_in_inverse_order_with_emitter_8': printed(pr),
            'ratio_inverse_over_forward': str(pr/pf), 'ratio_decimal': printed(pr/pf),
            'two_clicks_independent_clone_all_1089_pairs': 0,
            'two_clicks_same_6_unit_emitter': 0,
            'conditional_mass_response_of_unit_bump_forward_inverse': [printed(shifted), printed(-shifted)],
            'example_unconditional_three_separate_root_and_stock_readiness_forward_inverse': [printed(supply_f), printed(supply_r)],
            'example_unconditional_true_two_click_probability_forward_inverse': [printed(supply_f*pf), printed(supply_r*pr)],
            'bounded_errors_each_true_heat_flag_to_reject_zero_with_forward_central_rate': printed(pf/2)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    if p.parse_args().check:
        result = json.loads(json.dumps(run()))
        assert result == json.loads(Path(__file__).with_name('independent_results.json').read_bytes())
        print('2239 same reservoir, reciprocal double heat and hidden mass holdout verified')
    else:
        print(json.dumps(run(), indent=2))
