"""Local reference interferometer on the original physical spin-ice preparation."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
GRAPH = runpy.run_path(str(HERE.parent / "3199" / "check.py"))
MATERIAL = GRAPH["INPUT"]
_, COORD, EDGES, NEIGHBORS = GRAPH["graph"](MATERIAL["conventional_box"])
EDGE_NUMBER = {frozenset(edge): i for i, edge in enumerate(EDGES)}
ORIGINAL = [int(x) for x in MATERIAL["expected_final_bits_in_edge_order"]]
RAIL = [3, 42, 24]
FIXED = [6, 34, 63]
LOCAL = 3
BACKGROUND_MOVES = {
    "original": [],
    "one_rerouted_charge": [(56, 59)],
    "both_positive_dimers_intact_after_rerouting": [
        (6, 5), (34, 35), (52, 55), (57, 59), (85, 86), (92, 95)],
}
SPECTATOR = [1, 36, 7, 49, 28, 58, 23, 38]


def swaps(bits, moves):
    new = list(bits)
    for a, b in moves:
        assert set(EDGES[a]).intersection(EDGES[b]) and new[a] != new[b]
        new[a], new[b] = new[b], new[a]
    return new


def forces10(q, mobile, reference):
    # All K=1. Force multiplied by ten: 4 on a site, 1 on an incident bond.
    s = list(q)
    s[LOCAL] *= reference
    for site in FIXED + [mobile]:
        s[site] -= 1
    return [4 * x for x in s] + [s[a] + s[b] for a, b in EDGES]


def energy(q, mobile, reference):
    f = forces10(q, mobile, reference)
    return Fraction(sum(x * x for x in q), 2) - Fraction(sum(x * x for x in f), 200)


def spectrum_and_endpoint():
    old = json.loads((HERE.parent / "3210" / "inputs.json").read_text(encoding="utf-8"))
    real_moves = old["short_core_transfer_3_to_24"]
    loop = [EDGE_NUMBER[frozenset([a, b])] for a, b in zip(SPECTATOR, SPECTATOR[1:] + SPECTATOR[:1])]
    rows = {}
    for label, moves in BACKGROUND_MOVES.items():
        bits = swaps(ORIGINAL, moves)
        q = GRAPH["charges"](bits, EDGES, len(COORD))
        end = GRAPH["charges"](swaps(bits, real_moves), EDGES, len(COORD))
        assert all(end[i] - q[i] == (2 if i == 3 else -2 if i == 24 else 0)
                   for i in range(len(q)))
        readable = all(bits[loop[i]] != bits[loop[(i+1) % len(loop)]] for i in range(len(loop)))
        if readable:
            partner = list(bits)
            for i in loop:
                partner[i] ^= 1
            assert GRAPH["charges"](partner, EDGES, len(COORD)) == q
        undisturbed = not set(loop).intersection(e for pair in moves + real_moves for e in pair)
        assert sum(q[:32]) == 0
        frequencies = [energy(q, site, 1) - energy(q, site, -1) for site in RAIL]
        differences = [x - frequencies[-1] for x in frequencies]
        assert differences == [Fraction(-4, 5), Fraction(-1, 25), 0]
        f0 = forces10(q, 24, -1)
        f1 = forces10(q, 24, 1)
        norm2 = Fraction(sum((b-a)**2 for a, b in zip(f0, f1)), 100)
        assert norm2 == Fraction(16, 5)
        c = [sum(q[i] - int(i in FIXED) for i in NEIGHBORS[a]) for a in (3, 24)]
        endpoint = energy(end, 24, 1) - energy(q, 3, 1)
        assert endpoint == Fraction(3 * (c[1] - c[0]), 100)
        rows[label] = {
            "B_neighbor_sums_at_3_24": c, "relaxed_end_minus_start_Jzz": float(endpoint),
            "reference_splitting_Jzz_at_3_42_24": [float(x) for x in frequencies],
            "splitting_subtract_24": [float(x) for x in differences],
            "force_cloud_separation_squared_over_K": float(norm2),
            "eight_loop_alternates_in_prepared_background": readable,
            "all_addressed_swaps_disjoint_from_eight_loop": undisturbed,
        }
    return rows


def revival():
    omega, spread, cycles = 1.6, 0.001, 20
    total_time = 2 * math.pi * cycles / omega
    max_slip = 2 * math.pi * cycles * spread
    low = omega * (1 - spread)
    # In units Jzz=hbar=1; kBT<=1. All five active mode weights are positive.
    contrast = math.exp(-3.2/(2*low) * (1-math.cos(max_slip)) / math.tanh(low/2))
    near_error = .04 * math.sin(max_slip) / low
    onsite_error = .80 * math.sin(max_slip) / low
    q = GRAPH["charges"](ORIGINAL, EDGES, len(COORD))
    # Start each arm in thermal equilibrium at its own plus-reference force.
    # Work directly with all modes; unequal frequencies and a non-revival time.
    omegas = [1.22 + .08 * (j % 13) for j in range(len(COORD) + len(EDGES))]
    hold = 3.75
    phases = []
    for mobile in RAIL:
        up = [f/10 for f in forces10(q, mobile, 1)]
        down = [f/10 for f in forces10(q, mobile, -1)]
        phases.append(sum((f*f-g*g)/2 * (hold-math.sin(w*hold)/w)
                          + (f-g)*f*math.sin(w*hold)/w
                          for f, g, w in zip(up, down, omegas)))
    offsets = [v - phases[-1] for v in phases]
    assert all(abs(x - y*hold) < 1e-12 for x, y in zip(offsets, (.80,.04,0)))
    return {
        "nominal_hbar_omega_over_Jzz": omega, "cycles": cycles, "time_hbar_over_Jzz": total_time,
        "onsite_phase_relative_far_in_pi": .80 * total_time / math.pi,
        "neighbor_phase_relative_far_in_pi": .04 * total_time / math.pi,
        "half_cycle_visibility_at_zero_temperature": math.exp(-3.2 / omega),
        "allowed_relative_mode_frequency_offset": spread, "max_kBT_over_Jzz": 1,
        "thermal_visibility_lower_bound": contrast,
        "neighbor_phase_error_upper_rad": near_error, "onsite_phase_error_upper_rad": onsite_error,
        "pre_equilibrated_plus_arm_unequal_mode_test_hold": hold,
        "pre_equilibrated_relative_Ramsey_phases_radians": offsets,
        "residual_t_g_sufficient_for_0p01_probability_error": .01 / ((3 + math.sqrt(2)) * total_time),
    }


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(a) for a in x]
    return round(x, 9) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded({"round": 3217, "physical_backgrounds": spectrum_and_endpoint(),
                      "finite_frequency_readout": revival()})
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("3217 independent calculation verified")

