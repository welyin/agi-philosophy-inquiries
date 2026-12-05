"""Move a two-level circulation state through three real plaquettes of the old ladder."""
import argparse
import cmath
import hashlib
import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
CELLS = (2, 3, 4)


def baseline():
    old = json.loads((HERE.parent / "../archive_2561_2595/2595" / "results.json").read_text(encoding="utf-8"))
    row = next(r for r in old["rows"] if r["upper_occupation"] == "01000")
    assert row["bottom_signed_field"] == [0] * 5
    fields = {("t", i): ((-1)**i * int(bit)) for i, bit in enumerate("01000")}
    fields.update({("b", i): bit for i, bit in enumerate(row["bottom_signed_field"])})
    occupied = {1, 2}
    assert old["hole_row_column_zero_based"] == [[1, 1], [1, 2]]
    fields.update({("v", i): (0 if i in occupied else (-1)**i) for i in range(6)})
    return fields


def route(cell):
    return [(("t", cell), 1), (("v", cell+1), 1),
            (("b", cell), -1), (("v", cell), -1)]


def electric_fields(base, ns):
    fields = dict(base)
    for i, n in zip(CELLS, ns):
        for edge, sign in route(i):
            fields[edge] += sign * n
    return fields


def energy(fields):
    return sum((31 if label[0] == "v" else 32) * e * e for label, e in fields.items())


def gate(base, costs, dwell, accumulated_cross_phase=True):
    """Sum real loop routes after the two fixed positive output ports and n=1 reads."""
    e0 = energy(base)
    mat = [[0j]*2 for _ in range(2)]
    for b, middle, out in product(range(2), repeat=3):
        ns = (b, middle, out)
        cost = energy(electric_fields(base, ns)) - e0
        if not accumulated_cross_phase:
            cost = sum(n * d for n, d in zip(ns, costs))
        # Positive port of each receiver prep gives amplitude 1/2 per branch.
        prep = cmath.exp(1j * dwell * (costs[1]*middle + costs[2]*out)) / 4
        # The n=1 positive port on b=0 comes from winding, with its arm phase.
        meas = cmath.exp(-1j * dwell * costs[0] * (1-b)) / 4
        mat[out][b] += prep * meas * cmath.exp(-1j * dwell * cost)
    return mat


def bell_fidelity(mat):
    norm = sum(abs(z)**2 for row in mat for z in row)
    return abs(mat[0][0]+mat[1][1])**2 / (2 * norm)


def calculate():
    base = baseline()
    e0 = energy(base)
    costs = []
    for j in range(3):
        one = [int(k == j) for k in range(3)]
        costs.append(energy(electric_fields(base, one)) - e0)
    assert costs == [64, 250, 2]
    all_shifts = {0}
    max_intermediate = 0
    for ns in product(range(2), repeat=3):
        f = electric_fields(base, ns)
        e = energy(f)
        assert e-e0 == sum(n*d for n, d in zip(ns, costs)) - 62*(ns[0]*ns[1] + ns[1]*ns[2])
        for j in range(3):
            for direction in (-1, 1):
                current = dict(f)
                moves = route(CELLS[j])
                if direction < 0:
                    moves = list(reversed(moves))
                for edge, sign in moves:
                    current[edge] += sign * direction
                    max_intermediate = max(max_intermediate, abs(energy(current)-e))
                all_shifts.add(energy(current)-e)
    # Uniform work bank on [D,5D) with 6D finite levels; each accepted m sees
    # the same initial amplitude from every legal branch, even at intermediate steps.
    D = 1152
    assert max_intermediate <= D
    central = range(2*D, 4*D)
    assert all(D <= m+s < 5*D for s in all_shifts for m in central)
    guard = F(len(central), 4*D)
    dwell = math.pi/62
    mat = gate(base, costs, dwell)
    zero = gate(base, costs, dwell, accumulated_cross_phase=False)
    phase = cmath.exp(-1j * costs[0] * dwell)
    assert max(abs(mat[i][j] - (phase/8 if i == j else 0)) for i, j in product(range(2), repeat=2)) < 1e-12
    assert abs(bell_fidelity(zero)-.5) < 1e-12
    # A two-level local Wilson expectation after transfer, from an independent remote amplitude.
    example = [math.sqrt(3)/2, .5j]
    received = [sum(mat[i][j]*example[j] for j in range(2)) for i in range(2)]
    norm = sum(abs(z)**2 for z in received)
    wilson = received[1].conjugate()*received[0]/norm
    assert abs(wilson-example[1].conjugate()*example[0]) < 1e-12
    return {"baseline_field_energy_in_Delta": e0, "exclusive_top_edge_addresses": list(CELLS),
            "three_one_loop_costs_in_Delta": costs, "shared_edge_bilinear_cost_in_Delta": -62,
            "dwell_in_hbar_over_Delta": round(dwell, 11),
            "verified_maximum_partial_winding_energy_difference_in_enumerated_paths": max_intermediate,
            "work_bank_D_in_Delta": D, "per_bank_central_flag_probability": str(guard),
            "phase_referenced_port_and_input_address_success_before_work_guards": "1/64",
            "using_four_work_guards": str(F(1, 64)*guard**4),
            "with_two_additional_guarded_rewindings": str(F(1, 64)*guard**6),
            "conditional_bell_fidelity": round(bell_fidelity(mat), 12),
            "conditional_bell_fidelity_if_shared_cross_phase_cancelled": round(bell_fidelity(zero), 12),
            "receiver_W_expectation_imag_for_specified_test": round(wilson.imag, 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(calculate(), sort_keys=True, indent=2) + "\n").encode("utf-8")
    dest = HERE / "independent_results.json"
    if args.check:
        if dest.read_bytes() != raw:
            raise SystemExit("stored results differ")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
