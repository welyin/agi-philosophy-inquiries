"""Charge-odd lift of the actual 1840 pair on a Gauss-constrained work link."""
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
STATES = tuple(product((0, 1), repeat=2))  # at the upper trap: particle, antiparticle
EDGES = {
    "particle_first": ((0, 0), (1, 0)),
    "antiparticle_first": ((0, 0), (0, 1)),
    "antiparticle_after_particle": ((1, 0), (1, 1)),
    "particle_after_antiparticle": ((0, 1), (1, 1)),
}


@dataclass(frozen=True)
class Link:
    mean_lift: Q = Q(112)
    odd_lift: Q = Q(3)
    stiffness: Q = Q(4)
    offset: Q = Q(1, 4)
    boundary_flux: int = 0

    def energy(self, state, control=Q(0)):
        particle, antiparticle = state
        charge = particle - antiparticle
        flux = self.boundary_flux + charge
        field = self.stiffness * (flux - self.offset - control) ** 2 / 2
        return (particle + antiparticle) * self.mean_lift + charge * self.odd_lift + field

    def lines(self, control=Q(0)):
        return {key: self.energy(end, control) - self.energy(start, control)
                for key, (start, end) in EDGES.items()}

    def unloaded_bias(self, step):
        start = self.energy((0, 0))
        forward = self.energy((0, 0), step) - start
        backward = self.energy((0, 0), -step) - start
        return forward, backward, (backward - forward) / (2 * step)


def source():
    old = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1840" / "check.py"))
    slots = old["catalogue"]()
    rows = old["physical_inputs"]()
    selected = {}
    for tag, momentum in ((1, (3, 0, 0)), (2, (2, 2, 1))):
        assert slots[(tag,) * 3] == ("Dirac", momentum, 0)
        one = [float(r[1, tag, tag].real) for r in rows]
        independent = (sum(one) / 2) ** 3
        shared = sum(p ** 3 for p in one) / 2
        assert abs(independent - 1 / 729) < 1e-12 and abs(shared - 4 / 729) < 1e-12
        selected[str(tag) * 3] = {
            "momentum": momentum, "flag": 0,
            "unconditional_joint_six_flags_word_independent_shared": ["1/729", "4/729"],
        }
    assert len(slots) == 27
    old_work = json.loads((HERE.parent / "1895" / "independent_results.json").read_bytes())
    assert old_work["constant_null_generators"][1] == [0] * 7 + [1, -1, 0]
    return selected


def physical_moves():
    # Fermion modes a+, b+, a-, b-. Both number-preserving bilinears have
    # positive sign on these blocked pairs, including the second transfer.
    def bits(state):
        plus, minus = state
        return (1 - plus, plus, 1 - minus, minus)
    for start, end in EDGES.values():
        modes = list(bits(start))
        axis = next(i for i in range(2) if start[i] != end[i])
        low, upper = 2 * axis, 2 * axis + 1
        assert (modes[low], modes[upper]) == (1, 0)
        sign = (-1) ** sum(modes[:low])
        modes[low] = 0
        sign *= (-1) ** sum(modes[:upper])
        modes[upper] = 1
        assert tuple(modes) == bits(end) and sign == 1
        assert (end[0] - end[1]) - (start[0] - start[1]) == (1 if axis == 0 else -1)


def finite_bank(link):
    subdivisions = 8
    cap = 256 * subdivisions
    initial = 240 * subdivisions
    energies = {state: link.energy(state) * subdivisions for state in STATES}
    # Only energy *differences* must be integer numbers of subcells.
    def pulse(state, bank, edge):
        start, end = EDGES[edge]
        offset = energies[end] - energies[start]
        assert offset.denominator == 1
        shift = int(offset)
        if state == start and 0 <= bank - shift <= cap:
            return end, bank - shift
        if state == end and 0 <= bank + shift <= cap:
            return start, bank + shift
        return state, bank
    for edge in EDGES:
        for state, bank in product(STATES, range(cap + 1)):
            final, new_bank = pulse(state, bank, edge)
            assert pulse(final, new_bank, edge) == (state, bank)
            assert energies[final] + new_bank == energies[state] + bank
    paths = {}
    for first, second in (("particle_first", "antiparticle_after_particle"),
                          ("antiparticle_first", "particle_after_antiparticle")):
        state, bank = (0, 0), initial
        path = [bank / subdivisions]
        for edge in (first, second, second, first):
            state, bank = pulse(state, bank, edge)
            path.append(bank / subdivisions)
        assert state == (0, 0) and bank == initial
        paths[first] = path
    return {"levels": cap + 1, "step_over_h": "1/8", "paths_in_h": paths}


def run():
    reg = json.loads((HERE.parent / "1894" / "results.json").read_bytes())
    h = reg["common_work_quantum"]
    one = Link()
    other = replace(one, odd_lift=Q(4), offset=Q(1, 2))
    physical_moves()
    step = Q(1, 4)
    first, second = "particle_first", "antiparticle_first"
    rows = []
    for link in (one, other):
        lines = link.lines()
        sum_pair = link.energy((1, 1)) - link.energy((0, 0))
        assert sum_pair == lines[first] + lines["antiparticle_after_particle"]
        assert sum_pair == lines[second] + lines["particle_after_antiparticle"]
        inferred_g = lines[first] + lines[second] - sum_pair
        pos, neg, force = link.unloaded_bias(step)
        assert inferred_g == link.stiffness
        odd = (lines[first] - lines[second]) / 2 - force
        assert odd == link.odd_lift
        rows.append({"d_over_h": float(odd), "unloaded_force_over_h": float(force),
                     "unloaded_work_at_plus_minus_quarter_over_h": [float(pos), float(neg)]})
        assert all((x * 8).denominator == 1 for x in (pos, neg))
    for j in range(-4, 5):
        one_j, other_j = (replace(model, boundary_flux=j) for model in (one, other))
        for s in (Q(-3, 4), Q(0), Q(1, 2)):
            assert one_j.lines(s) == other_j.lines(s)
            offsets = {other_j.energy(state, s) - one_j.energy(state, s) for state in STATES}
            assert len(offsets) == 1
    assert one.lines(Q(1, 2))[first] == one.lines(Q(1, 2))[second]
    return {
        "source": source(), "clock_ratio": reg["K"], "work_unit": h,
        "ordinary_colourless_dirac_flavour_charge": [1, -1], "rest_mass": 3,
        "total_raising_lines_over_h": {k: float(v) for k, v in one.lines().items()},
        "field_stiffness_over_h_from_unbiased_lines": float(inferred_g),
        "same_conditional_lines_distinct_unloaded_control": rows,
        "heldout_plus_minus_half_bias_lines_over_h":
            [float(one.lines(Q(1, 2))[k]) for k in (first, second)],
        "d_max_abs_error_in_lower_units_at_two_h_over_30_budgets": round(h / 15, 13),
        "conditional_bank": finite_bank(one),
    }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    data = json.dumps(run(), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "independent_results.json"
    if arguments.check:
        if json.loads(target.read_bytes()) != json.loads(data):
            raise SystemExit("Stored results differ")
    else:
        target.write_bytes(data.encode("utf-8"))
    print("1896 charge-odd lift", sha256(data.encode("utf-8")).hexdigest()[:12])
