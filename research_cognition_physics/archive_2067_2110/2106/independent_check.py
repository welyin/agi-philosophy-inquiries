"""Late address and comparison records for the physical four-packet kernel."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations, product
from pathlib import Path


HERE = Path(__file__).resolve().parent
TIMES = (0, 1, 2, 3, 4, 8, 16)


def high_bits(state):
    return tuple(int(value != 0) for value in state[1])


def count_difference(state):
    bits = high_bits(state)
    return sum(bits[:2]) - sum(bits[2:])


def sign(number):
    return int(number > 0) - int(number < 0)


def late_geometry(state):
    bits = high_bits(state)
    return tuple(x ^ bits[0] for x in bits[1:])


def probabilities(mu, nu, states, key):
    grouped = {}
    for a, b, state in zip(mu, nu, states):
        pair = grouped.setdefault(key(state), [F(0), F(0)])
        pair[0] += a
        pair[1] += b
    correct = sum(max(a, b) for a, b in grouped.values()) / 2
    certain = sum(a+b for a, b in grouped.values() if a == 0 or b == 0) / 2
    return correct, certain


def move(distribution, matrix):
    return [sum(p * matrix[i,j] for i, p in enumerate(distribution) if p)
            for j in range(len(distribution))]


def run():
    cfg = json.loads((HERE.parent / "2095" / "inputs.json").read_bytes())
    assert cfg["charges"] == [1, 1] and cfg["packet_count"] == 4
    assert (cfg["spacing"], cfg["contact_exchange"], cfg["stop_gap"],
            cfg["low_kinetic"], cfg["tagged_kinetic"], cfg["fair_sides"]) == (
                2, 1, 2.5, .75, 3.25, True)
    recipe = json.loads((HERE.parent / "2105" / "results.json").read_bytes())
    module = spec_from_file_location("material_2095", HERE.parent / "2095" / "exact_flux.py")
    flux = module_from_spec(module)
    module.loader.exec_module(flux)
    states = [(stops, tags) for stops in product(range(2), repeat=2)
              for tags in product(range(3), repeat=4)
              if all(stops[k]+tags.count(k+1) == 1 for k in (0, 1))]
    kernel = flux.transition(states)
    assert len(states) == 21 and all(kernel[i,i] > 0 for i in range(21))
    assert all(sum(a != b for a, b in zip(high_bits(x), high_bits(y))) <= 1
               for i, x in enumerate(states) for j, y in enumerate(states) if kernel[i,j])
    # One fixed permutation interchanges the two old pair candidates and preserves each total.
    permuted = [states.index((stops, tags[2:]+tags[:2])) for stops, tags in states]
    assert all(kernel[i,j] == kernel[permuted[i],permuted[j]]
               for i, j in product(range(21), repeat=2))
    # Check berth relabelling for all three partitions, and their orientations.
    for order in permutations(range(4)):
        pi = [states.index((stops, tuple(tags[k] for k in order))) for stops, tags in states]
        assert all(kernel[i,j] == kernel[pi[i],pi[j]] for i,j in product(range(21), repeat=2))
    p = [F(count_difference(state) == 2, 2) for state in states]
    q = [F(count_difference(state) == -2, 2) for state in states]
    assert sum(p) == sum(q) == 1
    assert F(recipe["no_collisions"]["fixed_kinetic_offsets"]["balanced"]) == F(4,7)
    b = F(4,7)
    # The signed likelihood vector is constant on the two positive and two negative orbits.
    modes = [[sign(count_difference(s)) * int(sum(high_bits(s)) == h) for s in states]
             for h in (1, 2)]
    vectors = [move(v, kernel) for v in modes]
    coeff = [[y[next(i for i, c in enumerate(v) if c == 1)]
              for v in modes] for y in vectors]
    assert all(x > 0 for row in coeff for x in row)
    assert all(vectors[k][i] == sum(coeff[k][h]*modes[h][i] for h in (0,1))
               for k,i in product((0,1),range(21)))
    assert all(p[i]-q[i] == F(modes[1][i],2) for i in range(21))
    trace = coeff[0][0]+coeff[1][1]
    determinant = coeff[0][0]*coeff[1][1]-coeff[0][1]*coeff[1][0]
    assert 0 < trace < 2 and 0 < 4*determinant < trace*trace
    assert 1-trace+determinant > 0
    a, b_mode = F(0), F(1,2)
    geometry_rates = []
    settings = {"late_full": lambda s: s, "signed_high_difference": count_difference,
                "one_named_berth": lambda s: high_bits(s)[0],
                "next_four_children_relative": late_geometry,
                "total_high": lambda s: sum(high_bits(s))}
    rows = {}
    for t in range(max(TIMES)+1):
        geometry_rates.append(F(1,2)+2*a)
        if t in TIMES:
            pair = {name: probabilities(p,q,states,key) for name,key in settings.items()}
            assert pair["late_full"][0] == pair["signed_high_difference"][0]
            assert pair["late_full"][0] == F(1,2)+2*a+b_mode
            assert pair["next_four_children_relative"][0] == geometry_rates[-1]
            assert pair["total_high"] == (F(1,2), 0)
            if t == 1:
                assert pair["late_full"] == (1, 1)
                assert pair["next_four_children_relative"][1] == F(624,3025)
            if t == 4:
                assert min(p) > 0 and min(q) > 0
            if t >= 4:
                assert pair["late_full"][1] == 0
            rows[t] = {name: {"optimal_given_balanced": round(float(g),10),
                              "heralded_given_balanced": round(float(a),10),
                              "optimal_all_source_blocks": round(float(1-b+b*g),10)}
                       for name,(g,a) in pair.items()}
            if t <= 3:
                for name,(guess,herald) in pair.items():
                    rows[t][name]["exact_guess_and_herald"] = [str(guess),str(herald)]
        p, q = move(p,kernel), move(q,kernel)
        a,b_mode = a*coeff[0][0]+b_mode*coeff[1][0],a*coeff[0][1]+b_mode*coeff[1][1]
    assert geometry_rates[2] < geometry_rates[3] > geometry_rates[4]
    return {"balanced_source_probability": str(b), "signed_orbit_coefficient_rows": [
                [str(x) for x in row] for row in coeff],
            "unique_best_collision_count_for_late_relative_children": 3,
            "best_all_blocks_relative_geometry": round(float(1-b+b*geometry_rates[3]),10),
            "late_readout": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(run(), ensure_ascii=False, indent=2)+"\n").encode()
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        if data != path.read_bytes():
            raise SystemExit("2106 independent late receipt mismatch")
    else:
        path.write_bytes(data)
    print("2106 independent late receipt", hashlib.sha256(data).hexdigest()[:12])
