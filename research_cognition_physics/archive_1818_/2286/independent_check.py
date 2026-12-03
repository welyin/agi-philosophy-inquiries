"""A six-site integer-charge transport, its work stock, and two closed phase echoes."""
import argparse
import cmath
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from itertools import product
from math import pi, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
LENGTH = 6
FIXED = (0, 3)


@dataclass(frozen=True)
class State:
    sites: tuple
    links: tuple
    work: int


def verify(state, budget):
    assert state.work + sum(n*n for n in state.links) == budget
    assert state.work >= 0
    for x, field in enumerate(state.links):
        assert field-state.links[x-1] == FIXED.count(x)-state.sites.count(x)


def shift(state, direction, budget):
    """Origin rails to fresh destination rails, or the full reverse; paths keep names."""
    positions = list(state.sites)
    incoming = list(state.sites)
    links = list(state.links)
    work = state.work
    edges = range(LENGTH) if direction == 1 else reversed(range(LENGTH))
    for edge in edges:
        source = edge if direction == 1 else (edge+1) % LENGTH
        if source not in incoming:
            continue
        label = incoming.index(source)
        old = links[edge]
        links[edge] += direction
        work -= links[edge]**2-old**2
        positions[label] = (source+direction) % LENGTH
        verify(State(tuple(positions), tuple(links), work), budget)
    return State(tuple(positions), tuple(links), work)


def move(state, count, budget):
    for _ in range(abs(count)):
        state = shift(state, 1 if count > 0 else -1, budget)
    return state


def near(actual, wanted):
    assert abs(actual-wanted) < 2e-13, (actual, wanted)


def dot_echo(phases):
    overlap = sum(phases)/len(phases)
    return ((1+overlap.real)/2, (1+overlap.imag)/2, abs(overlap)**2)


def six_window_enclosure():
    """Certified enclosure using all 4**6 basis words; no role-sector reduction."""
    groups = []
    weights = [4**j for j in range(6)]
    for start in range(6):
        window = [(start+j) % 6 for j in range(3)]
        rest = [j for j in range(6) if j not in window]
        for singlet in window:
            tied_weight = sum(weights[j] for j in window if j != singlet)
            for outside in product(range(4), repeat=3):
                offset = sum(v*weights[j] for j, v in zip(rest, outside))
                groups.append(tuple(offset+c*tied_weight for c in (1,2,3)))
    assert len(groups) == 1152

    def apply(vector):
        # Identity plus eighteen times the mean window projector.
        result = vector.copy()
        for i, j, k in groups:
            total = vector[i]+vector[j]+vector[k]
            result[i] += total
            result[j] += total
            result[k] += total
        return result

    v = [1]*4096
    for _ in range(120):
        v = apply(v)
    image = apply(v)
    rayleigh = Fraction(sum(a*b for a,b in zip(v,image)), sum(a*a for a in v))
    # For a nonnegative matrix and strictly positive v, A v <= c v bounds rho(A).
    upper = max(Fraction(a,b) for a,b in zip(image,v))
    lower, upper = (rayleigh-1)/18, (upper-1)/18
    assert 324*(lower-Fraction(1,2))**2 <= 17 <= 324*(upper-Fraction(1,2))**2
    scale = 10**12
    endpoints = [lower*scale//1, -((-upper*scale)//1)]
    assert endpoints == [729061423645,729061423646]
    return endpoints


def calculate():
    budget = 18
    empty_field = State(FIXED, (0,)*6, budget)
    all_costs, final_work, cut_counts = [], [], []
    for steps in (1, 3):
        seam, ramp, integers = [], [], []
        for address in range(3):
            before = move(empty_field, address, budget)
            after = move(before, steps, budget)
            assert move(after, -steps, budget) == before
            cross = after.links[-1]-before.links[-1]
            integers.append(cross)
            seam.append(cmath.exp(1j*pi*cross))
            ramp.append(cmath.exp(2j*pi*(sum(after.sites)-sum(before.sites))/LENGTH))
            for x in range(6):
                assert 0 <= after.links[x] <= 2
            if steps == 3:
                assert after.sites == tuple(reversed(before.sites))
                assert after.links == tuple(n+1 for n in before.links)
                all_costs.append(before.work-after.work)
                final_work.append(after.work)
        cut_counts.append(integers)
        expected_cut = (2/3, .5, 1/9) if steps == 1 else (0, .5, 1)
        expected_ramp = (.25, .5+sqrt(3)/4, 1) if steps == 1 else (1, .5, 1)
        for actual, expected in zip(dot_echo(seam), expected_cut):
            near(actual, expected)
        for actual, expected in zip(dot_echo(ramp), expected_ramp):
            near(actual, expected)
    assert all_costs == [6,10,14] and final_work == [12,6,0]
    assert cut_counts == [[0,0,1], [1,1,1]]
    larger = 44
    initial = State(FIXED, (0,)*6, larger)
    for a in range(3):
        first = move(initial, a, larger)
        sixth = move(first, 6, larger)
        assert sixth.sites == first.sites
        assert sixth.links == tuple(n+2 for n in first.links)
        assert move(sixth, -6, larger) == first
    seam_page_return = sum(Fraction(r,3)**2 for r in (2,1))
    thermal_ready = Fraction(3,8) * Fraction(1,2)**18 / sum(Fraction(1,2)**j for j in range(19))
    return {
        "full_12_spins_six_window_max_enclosure_units_1e_minus12":six_window_enclosure(),
        "positive_integer_operator_dimension_and_iterations":[4096,120],
        "fixed_negative_sites": list(FIXED),
        "mobile_positive_count": 2, "start_total_energy_in_link_units": budget,
        "steps_tested": [1,3], "cut_crossings_in_each_code_branch": cut_counts,
        "three_steps_work_change_paid_by_each_branch": all_costs,
        "three_steps_last_work_reading": final_work,
        "cut_pi_echo_for_Bell_population": {
            "plus_port_one_three":["2/3","0"], "code_Bell_test_one_three":["1/9","1"]},
        "uniform_2pi_twist_echo_for_any_code": {
            "plus_port_one_three":["1/4","1"],"plus_y_one_three":["1/2+sqrt(3)/4","1/2"]},
        "partner_Bell_limit_if_record_survives": {
            "one_sharp_seam_hit": str(seam_page_return), "three_seam_hit_times": "1/3",
            "three_strokes_total_cut_count_only":"1","three_strokes_final_work_at_exact_initial_total_18":"1/3"},
        "known_source_conditional_ideal_hardware_and_bank_18":"3/8",
        "source_with_independent_truncated_thermal_bank_ratio_half_0_to_18":str(thermal_ready)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    file = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert file.read_text(encoding="utf-8") == result
    else:
        file.write_bytes(result.encode("utf-8"))
    print("2286 independent", sha256(result.encode("utf-8")).hexdigest()[:12])

