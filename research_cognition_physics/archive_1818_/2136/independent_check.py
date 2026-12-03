"""Reverse transport on oriented edges; compare two equally likely input histories."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent


def path(column):
    return ([(x, 0, x + 1, 0) for x in range(column)]
            + [(column, 0, column, 1)]
            + [(x, 1, x + 1, 1) for x in range(column, 4)])


def divergence(levels):
    net = Counter()
    for (x, y, u, v), n in levels.items():
        net[(x, y)] -= n
        net[(u, v)] += n
    return {station: value for station, value in net.items() if value}


def evaluate():
    initial_wire, observed_wire = path(0), path(4)
    edges = set(edge for column in range(5) for edge in path(column))
    delta = {e: int(e in observed_wire) - int(e in initial_wire) for e in edges}
    thermal = json.loads((HERE.parent / '2124' / 'inputs.json').read_bytes())
    theta = thermal['k_B_T_over_link_stiffness']
    cutoff, start = 46, 91
    assert len(edges) == 13 and not divergence(delta)
    current_shift = delta.copy()
    for step in range(6):
        moving_position = (4, 1) if step == 0 else tuple(observed_wire[-step][:2])
        original_before = divergence(Counter(initial_wire))
        moved = {e: current_shift[e] + int(e in initial_wire) for e in edges}
        target = Counter({(0, 0): -1})
        target[moving_position] += 1
        assert divergence(moved) == {s: n for s, n in target.items() if n}
        for shift in set(current_shift.values()):
            for m in range(1 - cutoff, cutoff):
                n = m + shift
                bank = start + m*m - n*n
                assert abs(n) <= cutoff and 0 <= bank <= 2*start
        if step < 5:
            current_shift[observed_wire[-1-step]] -= 1
    assert original_before == {(0, 0): -1, (4, 1): 1}
    assert all(current_shift[e] == -int(e in initial_wire) for e in edges)

    blocked_initial = {e: int(e in initial_wire) + 45*delta[e] for e in edges}
    lowest = []
    for column in range(5):
        n = {e: blocked_initial[e] + delta[e] for e in edges}
        balances = [start + blocked_initial[e]**2 - n[e]**2 for e in edges]
        for edge in reversed(path(column)):
            n[edge] -= 1
            balances.append(start + blocked_initial[edge]**2 - n[edge]**2)
        lowest.append(min(balances))
    assert lowest == [-89]*4 + [0]
    def energy(levels):
        return sum(x*x for x in levels.values())/2
    final_loop = energy(delta)
    assert final_loop == 5 and energy(Counter(initial_wire)) == energy(Counter(observed_wire))
    return dict(old_field_spectrum_cost_unit='K', ready_levels_per_link=2*cutoff-1,
                minimum_bank_for_five_routes=lowest,
                old_source_input_ratio_s4_to_s0=1, hit_then_unpinned_ratio=1,
                true_neutral_Gibbs_ratio_for_the_same_two_outcomes=round(math.exp(-final_loop/theta),12),
                separating_energy_for_the_outcomes_over_K=final_loop)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    raw = json.dumps(evaluate(), indent=2) + '\n'
    out = HERE / 'independent_results.json'
    if parser.parse_args().check:
        assert out.read_text(encoding='utf8') == raw
    else:
        out.write_text(raw, encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
