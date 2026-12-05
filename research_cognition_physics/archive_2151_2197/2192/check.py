"""Replay the fermion source, a finite reversible payout, two thermal contacts and clock kernels."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
SOURCE = json.loads((HERE/CFG["source"]).read_text(encoding="utf8"))
sys.dont_write_bytecode = True
OLD = runpy.run_path(str(HERE.parent/"2191"/"check.py"))
F = Fraction


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=2e-12)


def num(x):
    return float(f"{float(np.real(x)):.12g}")


def source_events():
    # Reconstruct the actual three-fermion columns and the old hopping term.
    hop = sum(OLD["bilinear"](i+3, i) for i in range(3))
    column = np.eye(20)[:, 0]
    columns = [column]
    for k in (1, 2, 3):
        column = hop@column/np.sqrt(k*(4-k))
        columns.append(column)
    material = np.column_stack(columns)
    same(material.T@material, np.eye(4))
    local = material.T@(hop+hop.T)@material
    contact = np.kron(local, np.eye(4))+np.kron(np.eye(4), local)
    diff = np.abs(np.arange(4)[:, None]-np.arange(4)).ravel()
    penalty = np.diag(SOURCE["delta_over_hop"]*diff**2)
    state = OLD["evolution"](penalty+contact, SOURCE["time_in_hbar_over_hop"])[:, 0]
    weights = abs(state)**2
    mean = np.dot(weights, diff**2)
    same(np.vdot(state, contact@state), -SOURCE["delta_over_hop"]*mean)
    published = json.loads((HERE.parent/"2191"/"results.json").read_text(encoding="utf8"))
    assert np.max(abs(weights.reshape(4, 4)-published["full_two_station_probabilities_kL_rows_kR_columns"])) < 1e-10
    return [weights[diff == i].sum() for i in range(4)], mean


def refund_permutation(bands):
    # All counts, all occupations of three integer coupons and a source-sign tag.
    def idx(side, k, l, bits):
        return ((side*4+k)*4+l)*8+bits
    def energy(k, l, bits):
        return (k-l)**2+sum(e for i, e in enumerate(bands) if (bits >> i) & 1)
    basis = 2*4*4*8
    column = np.arange(basis)
    phases = np.ones(basis, dtype=complex)
    for j in (3, 2, 1):
        image = np.arange(basis)
        step_phase = np.ones(basis, dtype=complex)
        for side in (0, 1):
            for low in range(4-j):
                u, v = (low+j, low) if side == 0 else (low, low+j)
                a, b = (u-1, v) if side == 0 else (u, v-1)
                for bits in range(8):
                    mask = 1 << (j-1)
                    if bits & mask:
                        continue
                    i0, i1 = idx(side, u, v, bits), idx(side, a, b, bits | mask)
                    assert energy(u, v, bits) == energy(a, b, bits | mask)
                    image[i0], image[i1] = i1, i0
                    step_phase[[i0, i1]] = -1j
        phases *= step_phase[column]
        column = image[column]
    assert len(set(column)) == basis
    for k in range(4):
        for l in range(4):
            d, low = abs(k-l), min(k, l)
            side = int(k < l)
            i = idx(side, k, l, 0)
            assert column[i] == idx(side, low, low, (1 << d)-1)
            same(phases[i], (-1j)**d)
    # Each occupied odd-gap coupon excites both half-energy cells in one
    # reversible resonance; one cell alone cannot absorb the whole coupon.
    split = np.eye(8, dtype=complex)
    split[np.ix_([4, 3], [4, 3])] = [[0, -1j], [-1j, 0]]
    energies = np.diag([2*q+a+b for q in range(2) for a in range(2) for b in range(2)])
    same(split@energies, energies@split)
    same(split.conj().T@split, np.eye(8))
    return basis


def swap_pop(angle_probability):
    u = np.eye(4, dtype=complex)
    c, s = np.sqrt(1-angle_probability), -1j*np.sqrt(angle_probability)
    u[np.ix_([1, 2], [1, 2])] = [[c, s], [s, c]]
    same(u.conj().T@u, np.eye(4))
    return u


def thermal(bands):
    rates, heat_means = {}, []
    double_hit = {}
    distributions = [{0: F(1)}]
    for b in bands:
        cold, hot = F(1, 1+4**b), F(1, 1+2**b)
        prep = (hot-cold)/(1-cold)
        first = np.kron(swap_pop(float(prep)), np.eye(2))
        second = np.kron(np.eye(2), swap_pop(0.5))
        energy = np.diag([n.bit_count() for n in range(8)])
        same(first@energy, energy@first)
        same(second@energy, energy@second)
        observed = defaultdict(float)
        initial_hot = 0.
        for a in (0, 1):
            for y in (0, 1):
                weight = float((cold if a else 1-cold)*(cold if y else 1-cold))
                initial = 4+2*a+y  # incoming paid cell is actually full
                before = first[:, initial]
                initial_hot += weight*sum(abs(before[k])**2 for k in range(8) if k & 2)
                after = second@before
                for k in range(8):
                    observed[(k & 1)-y] += weight*abs(after[k])**2
                same(first.conj().T@second.conj().T@after, np.eye(8)[:, initial])
        same(initial_hot, float(hot))
        plus, minus = hot*(1-cold)/2, cold*(1-hot)/2
        same([observed[1], observed[-1]], [float(plus), float(minus)])
        assert plus/minus == 2**b
        if b == 1:
            # Alternatively the two locations receive identical classical A
            # bits and identical B bits, with A and B still locally independent.
            correlated = (1-cold)*(cold+(1-cold)*prep**2)/4
            double_hit = {"product_supplies": str(plus**2),
                          "matched_initial_classical_bits_across_stations": str(correlated)}
            assert plus**2 == F(4, 225) and correlated == F(2, 45)
        law = {b: plus, 0: 1-plus-minus, -b: minus}
        cumulative = distributions[-1]
        for _ in (1, 2):  # two physically distinct halves, same preparation
            new = defaultdict(Fraction)
            for x, p in cumulative.items():
                for y, q in law.items():
                    new[x+y] += p*q
            cumulative = dict(new)
        distributions.append(cumulative)
        heat_means.append(b*(plus-minus))  # two halves, measured in Delta
        rates[str(b)] = {"p_cold": str(cold), "p_hot": str(hot),
                         "prep_swap_probability": str(prep), "B_up": str(plus),
                         "B_down": str(minus), "up_over_down": str(plus/minus)}
    totals = [sum(heat_means[:d], F(0)) for d in range(4)]
    for d, dist in enumerate(distributions):
        assert sum(dist.values()) == 1 and sum(k*p for k, p in dist.items()) == 2*totals[d]
    return rates, totals, double_hit


def geometry(delta):
    a = CFG["parking_radius_m"]
    ref_z, ref_rho = 27/26, math.sqrt(935)/26
    rr = math.hypot(ref_z, ref_rho)
    near, far = math.hypot(ref_z-1, ref_rho), math.hypot(ref_z+1, ref_rho)
    same([near/rr, far/rr], [0.75, 1.5])
    same(1/rr, (1/near+1/far)/2)
    kernel = [1/u-1/math.hypot(1, u) for u in CFG["hold_clock_radii_over_a"]]
    g, c = CFG["G_SI"], CFG["c_m_per_s"]
    signal = [-g*delta*k/(c**4*a) for k in kernel]
    needed = CFG["dimensionless_clock_resolution_example"]*c**4*a/(g*kernel[0])
    return {"r2_over_r1": num(kernel[1]/kernel[0]),
            "finite_reference_rho_z_over_a": [num(ref_rho), num(ref_z)],
            "parked_center_minus_ends_delta_nu_over_nu_per_one_Delta": list(map(num, signal)),
            "energy_J_for_first_clock_to_reach_example_resolution": num(needed)}


def compute():
    branches, mean = source_events()
    bands = CFG["band_numbers"]
    assert bands == [1, 3, 5]
    dimension = refund_permutation(bands)
    rates, totals, double_hit = thermal(bands)
    delta = CFG["h_J_s"]*SOURCE["hop_over_planck_Hz"]*SOURCE["delta_over_hop"]
    geo = geometry(delta)
    return {"source_abs_imbalance_0_1_2_3_all_ready": [float(f"{p:.10g}") for p in branches],
            "mean_stored_and_switch_off_work_over_delta": num(mean),
            "thermally_measured_mean_QB_over_delta_by_abs_imbalance": list(map(str, totals)),
            "all_ready_mean_QB_over_delta": num(sum(p*float(z) for p, z in zip(branches, totals))),
            "exact_sided_material_and_coupon_unitary_dimension": dimension,
            "material_bins_odd_gap_in_units_of_half_delta": rates,
            "both_local_Bs_rise_given_first_paid_tier_only": double_hit,
            "delta_J_from_2191_model_only": num(delta),
            "cold_contact_temperature_K": num(delta/(2*CFG["kB_J_per_K"]*math.log(4))),
            "warm_contact_temperature_K": num(delta/(2*CFG["kB_J_per_K"]*math.log(2))),
            "clock": geo}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(compute(), ensure_ascii=False, indent=2)+"\n").encode("utf8")
    dest = HERE/"results.json"
    if args.check:
        if dest.read_bytes() != data:
            raise SystemExit("Frozen output differs from recalculation")
    else:
        dest.write_bytes(data)
    print("2192 main", hashlib.sha256(data).hexdigest()[:12])

