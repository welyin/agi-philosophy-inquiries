"""Three resonators, all number-0/1/2 occupation outcomes. Standard library only."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path


def multiply(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def exp_matrix(h, t):
    size = len(h)
    ident = [[int(i == j) for j in range(size)] for i in range(size)]
    norm = max(sum(abs(x) for x in row) for row in h) * abs(t)
    scale = max(0, math.ceil(math.log2(norm / .25))) if norm else 0
    step = [[-1j*t*x / (2**scale) for x in row] for row in h]
    term, out = ident, [row[:] for row in ident]
    for order in range(1, 21):
        term = [[x/order for x in row] for row in multiply(term, step)]
        out = [[x+y for x, y in zip(a, b)] for a, b in zip(out, term)]
    for _ in range(scale):
        out = multiply(out, out)
    return out


def ring(count, hard_core=False, attraction=100.0):
    states = [s for s in itertools.product(range(2 if hard_core else count+1), repeat=3)
              if sum(s) == count]
    h = [[0j]*len(states) for _ in states]
    for col, state in enumerate(states):
        h[col][col] = -attraction*sum(n*(n-1)/2 for n in state)
        for site, n in enumerate(state):
            if not n:
                continue
            for direction in (-1, 1):
                dest = (site+direction) % 3
                target = list(state)
                target[dest] += 1
                target[site] -= 1
                if tuple(target) in states:
                    phase = cmath.exp(1j*direction*math.pi/6)
                    h[states.index(tuple(target))][col] += phase*math.sqrt(n*(state[dest]+1))
    return states, h


def weights(states, h, mode, t=None):
    initial = (1, 0, 0) if sum(states[0]) == 1 else (0, 1, 1)
    j = states.index(initial)
    if mode == "cubic":
        h2 = multiply(h, h)
        return [(h[i][j].conjugate()*h2[i][j]).imag for i in range(len(states))]
    u = exp_matrix(h, t)
    probs = [abs(row[j])**2 for row in u]
    assert abs(sum(probs)-1) < 1e-10
    return probs


def observables(states, p):
    def mean(f):
        return sum(prob*f(state) for state, prob in zip(states, p))
    def difference(f):
        return mean(lambda state: f(state, 1)-f(state, 2))
    def hole(s, i):
        return int(s[i] == 0 and sorted(s) == [0, 1, 1])
    h = difference(hole)
    d = difference(lambda s, i: int(s[i] == 2))
    single = difference(lambda s, i: int(sum(s) == 1 and s[i] == 1))
    moment = difference(lambda s, i: 1-s[i])
    vacant = difference(lambda s, i: int(s[i] == 0))
    not_one = difference(lambda s, i: int(s[i] != 1))
    assert max(abs(moment-(h-single-2*d)), abs(vacant-(h-single-d)),
               abs(not_one-(h-single))) < 1e-11
    return {"clean_hole": h, "deficit": moment, "empty": vacant, "not_one": not_one,
            "double_contrast": d, "all_doubles": mean(lambda s: int(2 in s))}


def display(value):
    if isinstance(value, dict):
        return {k: display(v) for k, v in value.items()}
    if isinstance(value, list):
        return [display(v) for v in value]
    if isinstance(value, float):
        return round(value+0.0, 10) or 0.0
    return value


def results():
    s1, h1 = ring(1)
    s2, h2 = ring(2)
    sc, hc = ring(2, True)
    def one(p):
        return sum(v*(s[1]-s[2]) for s, v in zip(s1, p))
    cs = one(weights(s1, h1, "cubic"))
    cf = observables(s2, weights(s2, h2, "cubic"))
    ch = observables(sc, weights(sc, hc, "cubic"))["clean_hole"]
    ratios = [ch/cs, cf["clean_hole"]/cs, cf["deficit"]/cs,
              cf["empty"]/cs, cf["double_contrast"]/cs]
    assert max(abs(a-b) for a,b in zip(ratios, [-1,-3,1,-1,-2])) < 1e-10
    rate_per_ns = 2*math.pi*.002   # candidate physical link J/h = 2 MHz
    def window(t_ns):
        t = rate_per_ns*t_ns
        vals = observables(s2, weights(s2, h2, "p", t))
        vals.update({"t_ns": t_ns, "one_particle": one(weights(s1,h1,"p",t)),
                     "projected_hard_core": observables(sc,weights(sc,hc,"p",t))["clean_hole"],
                     "conservative_sign_margin": abs(vals["clean_hole"])-2*vals["all_doubles"]})
        return vals
    windows = [window(t) for t in [0.4, 90, 95, 100]]
    w = [90 + i*.25 for i in range(41)]
    # Explicit preselected discrete sampling schedule, no continuous-window extremum inferred.
    readings = [window(t) for t in w]
    avg = {k: sum(v[k] for v in readings)/len(w) for k in windows[0]}
    assert windows[0]["clean_hole"]*windows[0]["deficit"] < 0
    assert avg["conservative_sign_margin"] > .95
    counter = []
    for doubled in [(0,2,0), (0,0,2)]:
        probs = {(0,1,1): .35, (1,0,1): .28, (1,1,0): .22, doubled: .15}
        counter.append(observables(list(probs), list(probs.values())))
    assert abs(counter[0]["not_one"]-counter[1]["not_one"]) < 1e-12
    # Check every extreme output record in the registered 0-, 1- and 2-quantum space.
    for state in itertools.product(range(3),repeat=3):
        if sum(state) <= 2:
            observables([state], [1.0])
    return display({"basis_order":s2, "J_over_h_MHz_candidate":2,
                    "attraction_over_h_MHz_candidate":200,
                    "cubic_coeff_single_and_projected_hole":[cs,ch], "cubic_full":cf,
                    "cubic_relative_hard_clean_deficit_empty_double":ratios,
                    "static_model_windows":windows,
                    "uniform_41_times_from_90_to_100_ns":avg,
                    "same_full_binary_readout_candidates":counter,
                    "all_trials_Hoeffding_95_one_sided_1000":3*math.sqrt(math.log(20)/2000)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(results(), indent=2, ensure_ascii=False)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
