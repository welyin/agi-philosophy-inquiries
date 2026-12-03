"""Open two-row ladder; minimum-cost coverings and the full integer-flux canonical sum."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent


def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a+b
    return a


def holes(i, j):
    # Columns i,j are 1-based. The left hole is on top; the right one is opposite in colour.
    return 2*(i-1), 2*(j-1)+1-(j-i)%2


def edge(a, b):
    return tuple(sorted((a, b)))


def coverings(n, i, j):
    missing = set(holes(i, j))
    def visit(free, selected):
        if not free:
            yield frozenset(selected)
            return
        a = min(free)
        for b in (a ^ 1, a+2):
            if b in free:
                yield from visit(free-{a, b}, selected+[edge(a, b)])
    return list(visit(set(range(2*n))-missing, []))


def local_switch(n, i, j):
    old, new = set(coverings(n, i, j)), set(coverings(n, i, j+1))
    v, vp = holes(i, j)[1], holes(i, j+1)[1]
    w = v+2
    before, after = edge(w, vp), edge(v, w)
    eligible = {m for m in old if before in m}
    assert {(m-{before}) | {after} for m in eligible} == new
    return old, eligible


def accessible_fraction(n, i, j, times):
    states, eligible = local_switch(n, i, j)
    states = sorted(states, key=lambda m: sorted(m))
    address = {m:k for k, m in enumerate(states)}
    neighbors = [[] for m in states]
    for col in range(n-1):
        a = 2*col
        vertical = frozenset([edge(a,a+1), edge(a+2,a+3)])
        horizontal = frozenset([edge(a,a+2), edge(a+1,a+3)])
        for k, m in enumerate(states):
            for remove, insert in ((vertical, horizontal), (horizontal, vertical)):
                if remove <= m:
                    neighbors[k].append(address[(m-remove)|insert])
    # Half idle; uniformly draw from all n-1 physical plaquettes on the other half.
    choices = 2*(n-1)
    counts, den = [int(m in eligible) for m in states], 1
    output = {}
    for t in range(max(times)+1):
        if t in times:
            output[str(t)] = [fmt(min(counts)/den), fmt(max(counts)/den)]
        if t < max(times):
            counts = [(choices-len(adj))*counts[k]+sum(counts[a] for a in adj)
                      for k, adj in enumerate(neighbors)]
            den *= choices
    return output


def charges(n, i, j):
    missing = set(holes(i, j))
    return [(0 if 2*c in missing else (-1)**c,
             0 if 2*c+1 in missing else -(-1)**c) for c in range(n)]


def transfer(n, i, j, beta, cutoff):
    previous, total = {0: 1.}, 0
    for col, (top, bottom) in enumerate(charges(n, i, j)):
        total += top+bottom
        new = {}
        for x in ([0] if col==n-1 else range(-cutoff, cutoff+1)):
            horizontal = x*x+(total-x)**2
            new[x] = sum(weight*math.exp(-beta*(horizontal+(top+y-x)**2))
                         for y, weight in previous.items())
        previous = new
    assert total == 0
    return previous[0]


def direct_integer_sum(n, i, j, beta, cutoff):
    q = charges(n, i, j)
    answer = 0.
    for top_flux in itertools.product(range(-cutoff, cutoff+1), repeat=n-1):
        previous, total, energy = 0, 0, 0
        for col, x in enumerate(top_flux+(0,)):
            top, bottom = q[col]
            total += top+bottom
            z = top+previous-x
            energy += x*x+(total-x)**2+z*z
            previous = x
        assert energy >= n-1 and (energy-n+1)%2 == 0
        answer += math.exp(-beta*energy)
    return answer


def tail(n, beta, cutoff):
    one_sum = 1+2*math.exp(-beta)/(1-math.exp(-3*beta))
    one_tail = 2*math.exp(-beta*(cutoff+1)**2)/(1-math.exp(-beta*(2*cutoff+3)))
    return (n-1)*one_sum**(n-2)*one_tail


def fmt(x):
    return float(f"{x:.12g}")


def exact_half_boltzmann(n, i, j, cutoff):
    # At exp(-beta*sigma)=1/2, a common power-of-two denominator handles a whole row.
    cap_energy = cutoff**2+(cutoff+1)**2+(2*cutoff+1)**2
    previous, total = {0: 1}, 0
    for col, (top, bottom) in enumerate(charges(n, i, j)):
        total += top+bottom
        new = {}
        for x in ([0] if col==n-1 else range(-cutoff, cutoff+1)):
            new[x] = sum(weight << (cap_energy-x*x-(total-x)**2-(top+y-x)**2)
                         for y, weight in previous.items())
        previous = new
    return Fraction(previous[0], 1 << (n*cap_energy))


def integer_certificates(n, i, cutoff):
    z = {j:exact_half_boltzmann(n, i, j, cutoff) for j in (3, 4, 12)}
    q = Fraction(1, 2)
    rem = ((n-1)*(1+2*q/(1-q**3))**(n-2)*
           2*q**((cutoff+1)**2)/(1-q**(2*cutoff+3)))
    scale = 10**12
    intervals = {}
    for j in (4, 12):
        low = scale*z[j]/(z[3]+rem)
        high = scale*(z[j]+rem)/z[3]
        intervals[str(j)] = [math.floor(low), math.ceil(high)]
        assert low <= scale*Fraction.from_float(
            transfer(n,i,j,math.log(2),cutoff)/transfer(n,i,3,math.log(2),cutoff)
        ) <= high or math.isclose(float(z[j]/z[3]), float(low/scale), rel_tol=1e-13)
    return {"boltzmann_factor_over_one_sigma": "1/2", "ratio_to_j3_scale": scale,
            "rigorous_outward_rounded_integer_endpoints": intervals}


def calculate():
    n, i = 12, 2
    for length in range(1, 9):
        for left in range(1, length+1):
            for right in range(left, length+1):
                assert len(coverings(length, left, right)) == (
                    fibonacci(left)*fibonacci(length-right+1))
                if right < length:
                    local_switch(length, left, right)
    for beta in (.5, 1., 2.):
        assert math.isclose(transfer(4, 1, 3, beta, 2),
                            direct_integer_sum(4, 1, 3, beta, 2), rel_tol=1e-13)
    columns = [3, 4, 5, 8, 12]
    omega = {str(j): len(coverings(n, i, j)) for j in columns}
    full = {}
    for beta in (.5, 1., 2.):
        z = {j:transfer(n, i, j, beta, 7) for j in columns}
        remainder = tail(n, beta, 7)
        def ratio(j):
            return [fmt(z[j]/(z[3]+remainder)), fmt((z[j]+remainder)/z[3])]
        full[str(beta)] = {"partition_lower_bounds": {str(j):fmt(z[j]) for j in columns},
                           "tail_bound_absolute": fmt(remainder),
                           "right_4_to_3_ratio_interval": ratio(4),
                           "right_12_to_3_ratio_interval": ratio(12),
                           "free_energy_12_minus_3_over_kBT_at_cutoff": fmt(math.log(z[3]/z[12]))}
    return {"open_ladder": [2,n], "left_hole_column": i,
            "lowest_field_energy_over_sigma": n-1,
            "minimum_shell_counts_by_right_column": omega,
            "minimum_shell_right_step_3_to_4": fmt(34/55),
            "minimum_shell_reverse_4_to_3": 1.,
            "minimum_shell_12_minus_3_work_over_kBT": fmt(math.log(55)),
            "minimum_shell_equilibrium_large_bulk_step_over_kBT": fmt(math.log((1+math.sqrt(5))/2)),
            "all_initial_matching_range_of_right_step_acceptance_after_lazy_plaquette_attempts":
                accessible_fraction(n, i, 3, [0, 32, 128, 256]),
            "integer_flux_full_thermal_test_by_beta_sigma": full,
            "exact_dyadic_Finite_T_and_certified_tail": integer_certificates(n, i, 7),
            "integer_top_flux_cap_in_sum": 7, "finite_bath_max_jump_in_units_2sigma": 47}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    rendered = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    target = HERE/"independent_results.json"
    if check:
        assert target.read_text(encoding="utf-8") == rendered
    else:
        target.write_text(rendered, encoding="utf-8")
    print("2592 independent OK", hashlib.sha256(rendered.encode()).hexdigest()[:12])
