"""Check the actual shortest strings, local conservative square gates and remote readouts."""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def rounded(value):
    value = round(float(value), 10)
    return value if value != 0 else 0.0


def shortest_paths():
    period = SOURCE["lattice_period"]
    target = tuple(SOURCE["end_displacement"])
    distance = sum(target)
    steps = [(axis, s) for axis in range(3) for s in (-1, 1)]
    paths = []
    for sequence in product(steps, repeat=distance):
        site = [0, 0, 0]
        for axis, s in sequence:
            site[axis] = (site[axis] + s) % period
        if tuple(site) == target:
            assert all(s == 1 and axis != 2 for axis, s in sequence)
            paths.append(sequence)
    assert sorted(seq.index((1, 1)) for seq in paths) == list(range(5))
    return len(paths)


def divergence_in(vertices):
    # 0=lower left, 1=lower right, 2=upper right, 3=upper left.
    b, r, t, l = vertices
    return np.array([-b-l, b-r, t+r, l-t])


def local_resonance():
    states = list(product(range(-1, 2), repeat=4))
    indices = {v:i for i,v in enumerate(states)}
    swap = np.eye(len(states))
    active = np.zeros_like(swap)
    for s in (-1,1):
        left = (0,0,s,s)
        right = (s,s,0,0)
        for old, new, adder in ((left,right,s), (right,left,-s)):
            i,j = indices[old], indices[new]
            swap[i,i] = 0
            swap[j,i] = active[i,i] = 1
            # One positive auxiliary carrier, opposite partner held at corner 0.
            # Moving bank starts at K, capacity 2K, integer unit K/2.
            current = np.array(old)
            bank = 2
            edges = (0,1,2,3) if adder == 1 else (3,2,1,0)
            sites = (1,2,3,0) if adder == 1 else (3,2,1,0)
            for edge, site in zip(edges,sites):
                prior = current[edge]
                current[edge] += adder * (1 if edge in (0,1) else -1)
                bank += prior**2 - current[edge]**2
                assert 0 <= bank <= 4 and max(abs(current)) <= 1
                added_charge = np.zeros(4)
                added_charge[site] += 1
                added_charge[0] -= 1
                assert np.array_equal(divergence_in(current)-divergence_in(old), added_charge)
            assert tuple(current) == new and bank == 2
    eye = np.eye(len(states))
    h = swap @ active
    for diag in [[sum(n*n for n in st) for st in states],
                 *np.array([divergence_in(st) for st in states]).T]:
        d = np.diag(diag)
        assert np.array_equal(d@h, h@d)
    assert np.array_equal(swap@swap,eye) and np.array_equal(h@h,active)
    gamma = 0.371
    # Reversibly write swap's minus eigenflag, phase it, unwrite; correct active phase.
    eigenflag = (eye+swap)/2 + np.exp(2j*gamma)*(eye-swap)/2
    conditional = eye+(np.exp(-1j*gamma)-1)*active
    expected = eye+(math.cos(gamma)-1)*active-1j*math.sin(gamma)*h
    assert np.allclose(conditional@eigenflag, expected, atol=1e-13)
    return int(np.trace(active))


def fields_for_route(j, s):
    local = []
    for p in range(4):
        local.append((s*int(p<j), s*int(p+1==j), s*int(p>=j), s*int(p==j)))
    return local


def assembled(s):
    weights = SOURCE["uniform_hopping_in_units_g"]
    h = np.zeros((5,5))
    for j in range(5):
        states = fields_for_route(j,s)
        for p, quads in enumerate(states):
            if quads == (0,0,s,s):
                assert p == j
                h[j+1,j] = weights[p]
            elif quads == (s,s,0,0):
                assert p+1 == j
                h[j-1,j] = weights[p]
    return h


def run():
    count = shortest_paths()
    local_active = local_resonance()
    h = assembled(1)
    assert np.array_equal(h,assembled(-1)) and np.array_equal(h,h.T)
    eigen, vec = np.linalg.eigh(h)
    def evolve(t):
        return (vec*np.exp(-1j*t*eigen))@vec.T

    t = math.pi * SOURCE["direct_endpoint_time_over_pi"]
    tau = math.pi * SOURCE["phase_echo_half_time_over_pi"]
    actual = abs(evolve(t)[-1,0])**2
    closed = ((2+math.cos(math.sqrt(3)*t)-3*math.cos(t))/6)**2
    assert abs(actual-closed) < 1e-13
    parity = np.diag([(-1)**j for j in range(5)])
    u = evolve(tau)
    assert np.allclose(u@parity@u,parity)
    p = abs(u[:,0])**2
    dephased = np.diag(p)
    rho = u@parity@dephased@parity@u.conj().T
    assert abs(rho[0,0]-p@p) < 1e-13
    assert abs((evolve(2*tau)[0,0]).real**2 - abs(evolve(2*tau)[0,0])**2)<1e-13

    # Finite sequence of local pulses; no SciPy and no small-step assumption in product.
    m = SOURCE["trotter_steps"]
    single = np.eye(5, dtype=complex)
    for p_index in range(4):
        angle = t*h[p_index+1,p_index]/m
        step = np.eye(5, dtype=complex)
        ix = np.ix_([p_index,p_index+1],[p_index,p_index+1])
        step[ix] = [[math.cos(angle), -1j*math.sin(angle)],
                    [-1j*math.sin(angle), math.cos(angle)]]
        single = step @ single
    compiled = np.linalg.matrix_power(single,m)
    norm_error = np.linalg.norm(compiled-evolve(t),ord=2)
    product_bound = 3*t*t/(2*m)
    assert norm_error <= product_bound
    err = SOURCE["error_example"]
    read_budget = t*(2*err["fractional_hopping_bound"]+
                        err["diagonal_residual_over_g"])+err["detector_absolute_error"]
    return {
        "local_levels_checked": 81, "active_signed_local_words": local_active,
        "full_integer_minimum_shell_per_root_sign": count, "field_energy_in_K": 2.5,
        "hopping_spectrum_over_g": [rounded(i) for i in eigen],
        "target_at_pi": rounded(actual),
        "half_time_route_probabilities": [rounded(i) for i in p],
        "return_after_phase_echo": 1,
        "return_after_hidden_route_record": rounded(rho[0,0].real),
        "return_no_phase_no_record": rounded(abs(evolve(2*tau)[0,0])**2),
        "relative_hopping_calibration_example": {
            "all_source_conditional_probability_interval":
                [rounded(max(0,actual-read_budget)),rounded(min(1,actual+read_budget))]},
        "sequential_local_compilation": {
            "complete_slices": m, "square_pulses": 4*m,
            "charged_hop_slots_at_most_excluding_control": 32*m,
            "endpoint_probability": rounded(abs(compiled[-1,0])**2),
            "operator_norm_error": rounded(norm_error), "analytical_upper_bound": rounded(product_bound)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "results.json"
    data = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if parser.parse_args().check:
        if dest.read_bytes() != data:
            raise ValueError("local gate, propagation or material calibration result changed")
    else:
        dest.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
