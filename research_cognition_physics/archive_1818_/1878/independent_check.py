"""First causal access to a membership decision after the same recorded paid debit."""

import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent
N, TARGET, DEBIT = 128, 0, 2
FULL = (1 << N) - 1


def bits(sites):
    return sum(1 << site for site in sites)


def affine(normal, parity):
    return bits(x for x in range(N) if (x & normal).bit_count() % 2 == parity)


def in_planes_and_out_planes():
    inside = [affine(a, 0) for a in range(1, N) if (a & DEBIT).bit_count() % 2 == 0]
    outside = [affine(a, 1) for a in range(1, N) if (a & DEBIT).bit_count() % 2 == 1]
    return inside, outside


def pair_indistinguishable(inside, outside, visible):
    # TARGET and DEBIT are known empty. Inside has no remaining unknown hole;
    # outside still must choose one legitimate extra hole.
    inside_stock = inside ^ bits([TARGET, DEBIT])
    outside_without_debit = outside ^ bits([DEBIT])
    if inside_stock & ~outside_without_debit & visible:
        return False
    wrong = (outside_without_debit & ~inside_stock & visible).bit_count()
    return wrong == 1 or (wrong == 0 and bool(outside_without_debit & ~visible))


def earliest_decisive_prefix(order, inside, outside):
    seen = bits([TARGET, DEBIT])
    for radius, site in enumerate(order):
        seen |= 1 << site
        if not any(pair_indistinguishable(a, b, seen) for a in inside for b in outside):
            return radius
    raise AssertionError("Full physical address record still ambiguous")


def calculate():
    original = json.loads((HERE.parent/"1877/independent_results.json").read_bytes())
    previous = json.loads((HERE.parent/"1877/results.json").read_bytes())
    quick_ten = original["rows"][0]["optimal_nonadaptive_subset_of_four_flat"]["example_nonzero_offsets"]
    assert len(quick_ten) == 10
    inside, outside = in_planes_and_out_planes()
    assert len(inside) == 63 and len(outside) == 64
    a, b = affine(1, 0), affine(2, 1)
    a_start, b_start = a ^ (1 << TARGET), b ^ (1 << 3)
    assert a_start & b_start & (1 << DEBIT)
    a_end, b_end = a_start ^ (1 << DEBIT), b_start ^ (1 << DEBIT)
    assert a_end.bit_count() == b_end.bit_count() == 62
    assert a_end & (1 << TARGET) == b_end & (1 << TARGET) == 0
    equal = FULL ^ (a_end ^ b_end)
    slow = [TARGET] + [site for site in range(1, N) if equal & (1 << site)]
    slow += [site for site in range(N) if site not in slow]
    fast = [TARGET] + quick_ten + [site for site in range(N) if site != TARGET and site not in quick_ten]
    first_different = next(i for i, site in enumerate(slow) if (a_end ^ b_end) & (1 << site))
    assert first_different == equal.bit_count() == 66
    # Maximal count for any pair with opposite decisions; the second hole in b is optimized.
    max_agreement = max(N - ((ai ^ bits([TARGET, DEBIT])) ^ (bo ^ bits([DEBIT]))).bit_count() + 1
                        for ai in inside for bo in outside)
    assert max_agreement == 66
    min_slow = earliest_decisive_prefix(slow, inside, outside)
    min_fast = earliest_decisive_prefix(fast, inside, outside)
    assert min_slow == 66 and min_fast <= 10
    two_pairs = [[1, 3], [4, 6]]
    def permit(stock):
        return all(((stock >> i) ^ (stock >> j)) & 1 == 0 for i, j in two_pairs)
    for ai in inside:
        assert permit(ai ^ bits([DEBIT, TARGET])) and permit(ai ^ bits([DEBIT]))
    for bo in outside:
        for other in range(N):
            if other != DEBIT and bo & (1 << other):
                assert not permit(bo ^ bits([DEBIT, other]))
    # Any <=3 query offsets, together with d, span <=4 binary dimensions; map
    # this span into the canonical 4-flat fixing d. Test all representatives.
    representatives = 0
    for nread in range(4):
        for sites in itertools.combinations([q for q in range(16) if q not in (TARGET, DEBIT)], nread):
            vis = bits([TARGET, DEBIT, *sites])
            assert any(pair_indistinguishable(ai, bo, vis) for ai in inside for bo in outside)
            representatives += 1
    # Four six-edge traversals for a four-qubit bus, eight local captures/undo,
    # twice the 13-gate XOR+negative-controls predicate encoder, one actual contact.
    time = 24 + Fraction(8 + 2*13, 10) + 1
    assert time < 30 < 66
    leg_accept = Fraction(previous["leg_choice_accept"])
    addr_leg = leg_accept / (5 * N)
    return {
        "old_member_test_sites": quick_ten,
        "complete_history_common_named_debit": DEBIT, "new_held_out_target": TARGET,
        "pairs_of_opposite_membership_planes_after_named_debit": len(inside)*len(outside),
        "old_holes_inside_outside": [TARGET,3], "lower_occupation_each": a_end.bit_count(),
        "slow_equal_slots_including_zero": equal.bit_count(),
        "first_physical_link_radius_with_any_difference_in_witness": first_different,
        "identifiability_radius_all_valid_stocks_fast_and_slow": [min_fast, min_slow],
        "optimal_nonadaptive_probes_given_recorded_debit": two_pairs,
        "inadequate_three_or_fewer_canonical_subsets": representatives,
        "decision_fast_route_plus_restore_upper_in_hop_times": float(time),
        "relative_error_lower_slow_before_66_for_equal_prior_witness": 0.5,
        "one_old_random_instrument_named_address_and_leg": str(addr_leg),
        "two_specified_address_leg_draws": str(addr_leg**2),
        "stationary_six_same_both_layouts_if_long_guarded": previous["sparse_with_physical_guard"]["stationary_six"],
        "stationary_six_same_if_long_unguarded": previous["full_unguarded"]["stationary_six"]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE/"independent_results.json"
    if args.check:
        if result != json.loads(path.read_bytes()):
            raise SystemExit("Registered result differs")
        print("1878 independent verified", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
