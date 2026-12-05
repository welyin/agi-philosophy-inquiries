"""有限热物料、两份控制记录与具名付款。默认首次冻结，--check 逐字复验。"""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUT = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
PORTS = tuple("HLRB")
ORDINARY = PORTS[:3]
ROUTES = INPUT["route_counts"]
DEN = sum(ROUTES.values())
TICKS = INPUT["tick_count"]
N = INPUT["site_count"]
P = {port: F(INPUT["incoming_excitation_probabilities"][port]) for port in PORTS}
FLAG = F(INPUT["flag_one_probability"])


def enumerate_one_tick(n, enabled):
    """Average over actual uniform integer pages and addresses. Row receives column."""
    size = N + len(PORTS)
    counts = [[0] * size for _ in range(size)]
    index = {port: N + i for i, port in enumerate(PORTS)}
    for route, multiplicity in ROUTES.items():
        for address in range(INPUT["address_count"]):
            permutation = list(range(size))
            if route in ORDINARY:
                a, b = address % N, index[route]
            elif len(route) == 2:
                a, b = (index[port] for port in route)
            elif route == "B" and enabled:
                a, b = address % n, index["B"]
            else:
                a = b = 0
            permutation[a], permutation[b] = permutation[b], permutation[a]
            for dest, src in enumerate(permutation):
                counts[dest][src] += multiplicity
    denom = DEN * INPUT["address_count"]
    assert all(sum(row) == denom for row in counts)
    assert all(sum(row[j] for row in counts) == denom for j in range(size))
    return [[F(v, denom) for v in row] for row in counts]


def ledger(n, enabled):
    weighted_permutations = enumerate_one_tick(n, enabled)
    sites = [P["H"]] * N
    paid = dict.fromkeys(PORTS, F(0))
    for _ in range(TICKS):
        x, y = sites[0], sites[-1]
        average = (n * x + (N - n) * y) / N
        incoming = {port: F(ROUTES[port], DEN) * (P[port] - average) for port in ORDINARY}
        incoming["B"] = enabled * F(ROUTES["B"], DEN) * (P["B"] - x)
        for edge in ("HL", "HR", "LR"):
            left, right = edge
            flow = F(ROUTES[edge], DEN) * (P[left] - P[right])
            incoming[left] += flow
            incoming[right] -= flow
        material = sites + list(P.values())
        evolved = [sum(c * value for c, value in zip(row, material)) for row in weighted_permutations]
        for j, port in enumerate(PORTS):
            assert incoming[port] == P[port] - evolved[N + j]
            paid[port] += incoming[port]
        assert sum(incoming.values()) == sum(evolved[:N]) - sum(sites)
        sites = evolved[:N]
    outgoing = {port: TICKS * P[port] - paid[port] for port in PORTS}
    initial_cold = N * F(INPUT["initial_site_probability"])
    initial_hot = N * P["H"]
    field_and_weights = initial_cold + sum(sites) + sum(outgoing.values()) + INPUT["feedback_weight_initial_excitation"]
    assert field_and_weights == initial_cold + initial_hot + TICKS * sum(P.values()) + 1
    return {
        "net_into_network": paid, "outgoing_carrier_energy": outgoing,
        "X_mean_per_site": sites[0], "other_mean_per_site": sites[-1],
        "four_site_energy": sum(sites), "preheat_return": initial_cold,
        "preheat_increase": initial_hot - initial_cold,
        "final_energy_all_gap_carriers_and_weights": field_and_weights,
    }


def successor(n):
    page = F(ROUTES["B"], DEN)
    # Independent addresses, exact enumeration of the two contacts.
    address_pairs = INPUT["address_count"] ** 2
    same = F(sum(i % n == j % n for i in range(INPUT["address_count"])
                 for j in range(INPUT["address_count"])), address_pairs)
    second_excited = same * P["B"] + (1 - same) * P["H"]
    paid = FLAG * page**2 * second_excited
    total_ordinary = sum(F(ROUTES[p], DEN) for p in ORDINARY)
    common_mode = total_ordinary * n / N
    return {
        "address_repeat": same, "flag_and_both_pages": FLAG * page**2,
        "first_output_given_two_authorized_contacts": P["H"],
        "second_output_given_two_authorized_contacts": second_excited,
        "new_payee_energy_per_launch": paid, "original_payer_remainder_per_launch": 1 - paid,
        "common_mode_response_in_units_of_shunt": common_mode / (common_mode + page),
    }


def encode(obj):
    if isinstance(obj, F):
        return {"exact": str(obj), "decimal": round(float(obj), 12)}
    if isinstance(obj, dict):
        return {key: encode(value) for key, value in obj.items()}
    return obj


def calculate():
    assert DEN == 320 and INPUT["address_count"] % N == 0
    outcomes = {}
    successor_reads = {}
    for n in INPUT["local_contact_sizes"]:
        assert INPUT["address_count"] % n == 0
        for enabled in (0, 1):
            outcomes[f"X{n}_flag{enabled}"] = ledger(n, enabled)
        successor_reads[f"X{n}"] = successor(n)
    assert outcomes["X1_flag0"] == outcomes["X3_flag0"]
    diff = successor_reads["X3"]["new_payee_energy_per_launch"] - successor_reads["X1"]["new_payee_energy_per_launch"]
    assert diff == F(1, 5120)
    return encode({"round": 2391, "ticks": TICKS,
                   "finite_gap_carriers_including_weights": N * 2 + TICKS * len(PORTS) + 2,
                   "branch_ledger_in_gap_units": outcomes, "successor": successor_reads,
                   "all_launch_payee_difference": diff})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    target = ROOT / "results.json"
    if args.check:
        if target.read_bytes() != payload:
            raise SystemExit("results.json mismatch")
    else:
        with target.open("xb") as out:
            out.write(payload)
    print("2391", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
