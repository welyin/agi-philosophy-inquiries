"""Independent harmonic-ring heat-receiver audit. Standard library only."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


def laplacian(row):
    n = len(row)
    return [2 * row[j] - row[j - 1] - row[(j + 1) % n] for j in range(n)]


def orbits(n, bonds):
    remaining = set(range(n))
    result = []
    while remaining:
        pending = [min(remaining)]
        seen = set(pending)
        while pending:
            j = pending.pop()
            for r in bonds:
                reflected = (2 * r + 1 - j) % n
                if reflected not in seen:
                    pending.append(reflected)
                    seen.add(reflected)
        remaining -= seen
        result.append(sorted(seen))
    return result


def primitive(row):
    divisor = math.gcd(*row) or 1
    return [x // divisor for x in row]


def audit_dark_space(n, bonds):
    """Integer Krylov test with no reflection assumption in the measured rows."""
    basis = {}
    groups = orbits(n, bonds)
    for r in bonds:
        row = [int(j == r) - int(j == (r + 1) % n) for j in range(n)]
        for _ in range(n):
            assert all(sum(row[j] for j in group) == 0 for group in groups)
            current = list(row)
            for k, x in enumerate(current):
                if not x:
                    continue
                if k not in basis:
                    basis[k] = primitive(current)
                    break
                pivot = basis[k]
                current[:] = primitive([pivot[k] * a - x * b
                                        for a, b in zip(current, pivot)])
            row = laplacian(row)
    assert len(basis) == n - len(groups)
    return groups


def finite_window(n, source, bonds, cutoff=60):
    """Taylor series for actual relative velocities, then integrate their squares."""
    pos = [0] * n
    vel = [int(j == source) for j in range(n)]
    coefficients = {bond: [] for bond in bonds}
    for order in range(cutoff + 1):
        accel = [-k for k in laplacian(pos)]
        for r in bonds:
            s = (r + 1) % n
            diff = vel[r] - vel[s]
            coefficients[r].append(F(diff, math.factorial(order)))
            accel[r] -= diff
            accel[s] += diff
        pos, vel = vel, accel

    normalized_power = [F(0)] * (2 * cutoff + 1)
    for coeff in coefficients.values():
        for i, x in enumerate(coeff):
            if x:
                for j, y in enumerate(coeff):
                    if y:
                        normalized_power[i + j] += 2 * x * y
    significant = next((k for k, a in enumerate(normalized_power) if a), None)
    if len(bonds) == 1:
        r = bonds[0]
        distance = lambda a, b: min((a - b) % n, (b - a) % n)
        left = distance(source, r)
        right = distance(source, (r + 1) % n)
        if left == right:
            assert significant is None
        elif n % 2:
            h = min(left, right)
            assert significant == 4 * h
            assert normalized_power[4 * h] == F(2, math.factorial(2 * h) ** 2)
    values = {}
    for t in (F(1, 4), F(1, 2), F(1)):
        # Horner-integral of the power series with exact rational coefficients.
        total = F(0)
        for k in reversed(range(len(normalized_power))):
            total = (total + normalized_power[k] / (k + 1)) * t
        values[str(t)] = round(float(total), 14)
    return {"received_fraction_by_time": values,
            "first_heat_power_of_time": significant + 1 if significant is not None else None,
            "leading_coefficient_heat_fraction": (
                str(normalized_power[significant] / (significant + 1))
                if significant is not None else "0")}


def calculate():
    tests = 0
    for size in range(3, 15):
        bond_sets = [(0,), tuple(range(size))] + [(0, r) for r in range(1, size)]
        for bonds in bond_sets:
            groups = audit_dark_space(size, bonds)
            if len(bonds) == 2:
                is_complete = math.gcd(size, 2 * (bonds[1] - bonds[0])) <= 2
                assert (len(groups) == 1) == is_complete
            tests += 1
    n = 9
    cutoff = 60
    cases = {}
    for j, bonds in ((0, (0,)), (2, (0,)), (4, (0,)), (5, (0,)),
                     (5, (0, 3)), (5, (0, 1)), (0, (0, 3))):
        group = next(g for g in orbits(n, bonds) if j in g)
        case = finite_window(n, j, bonds, cutoff)
        case.update({"source_site": j, "receiving_bonds_left_endpoints": bonds,
                     "source_orbit": group, "stationary_platform_fraction": "1/9",
                     "eventual_received_fraction": str(1 - F(1, len(group)))})
        cases[f"site{j}_bonds" + "_".join(map(str, bonds))] = case
    e = math.exp(8) * 8 ** (cutoff + 1) / math.factorial(cutoff + 1)
    bound = 4 * (8 * e + 4 * e * e)
    assert bound < 2e-22
    return {
        "units": "m=k=each gamma=impulse=1; E_input=1/2; t in sqrt(m/k)",
        "ring_size": n,
        "integer_observability_and_reflection_checks": tests,
        "finite_window_taylor_order": cutoff,
        "absolute_truncation_error_fraction_t_le_1_for_up_to_2_bonds": f"{bound:.5e}",
        "display_rounding_absolute_error": 5e-15,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = Path(__file__).with_name("independent_results.json")
    encoded = (json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if args.check:
        if json.loads(path.read_bytes()) != json.loads(encoded):
            raise SystemExit("independent result mismatch")
    else:
        path.write_bytes(encoded)
    print("PASS", hashlib.sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
