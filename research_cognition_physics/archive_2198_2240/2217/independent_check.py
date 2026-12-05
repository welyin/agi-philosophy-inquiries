"""Use the original 2216 resonant contact once more, without retrieving B's receipt."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def close(x, y):
    np.testing.assert_allclose(x, y, atol=4e-14, rtol=4e-14)


def one_station_chain(theta):
    path = HERE.parent / "2216" / "check.py"
    spec = importlib.util.spec_from_file_location("material2216", path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    words = list(itertools.product(range(2), repeat=3))  # L,A,B

    def pulse(left, right, angle):
        matrix = np.zeros((8, 8), complex)
        for col, word in enumerate(words):
            out = original.exchange({word: 1}, left, right, angle)
            for row, amplitude in out.items():
                matrix[words.index(row), col] = amplitude
        energy = np.diag([sum(word) for word in words])
        close(matrix @ energy, energy @ matrix)
        close(matrix.conj().T @ matrix, np.eye(8))
        return matrix

    paid = np.eye(8)[:, [words.index((1, a, 0)) for a in (0, 1)]]
    tapped = pulse(0, 1, theta)
    transfer = pulse(1, 2, np.pi/4)
    rise = np.diag([w[2] == 1 for w in words]) @ transfer @ tapped @ paid
    after = tapped @ rise
    returned = after[[words.index((0, a, 1)) for a in (0, 1)], :]
    close(returned, -np.sin(theta)*np.eye(2)/np.sqrt(2))
    rise_effect = rise.conj().T @ rise
    good_effect = returned.conj().T @ returned
    close(rise_effect, np.diag([1/12, 1/2]))
    close(good_effect, np.eye(2)/12)
    # Storing the intermediate donor population splits the same column into two Kraus paths.
    pieces = []
    for l in (0, 1):
        mark = np.diag([w[0] == l for w in words])
        out = (tapped @ mark @ rise)[[words.index((0, a, 1)) for a in (0, 1)], :]
        pieces.append(out)
    close(sum(pieces), returned)
    return rise_effect, good_effect, returned, pieces


def event_statistics(diagonal, both_b_empty, rise, good):
    state = np.diag(diagonal)
    probs = {}
    for a, b in itertools.product("RG", repeat=2):
        effects = {"R": rise, "G": good}
        probs[a+b] = both_b_empty*np.trace(state @ np.kron(effects[a], effects[b])).real
    ratios = {key: value/probs["GG"] for key, value in probs.items()}
    p1 = (ratios["RG"]-1)/5
    p2 = (ratios["GR"]-1)/5
    x = (ratios["RR"]-ratios["RG"]-ratios["GR"]+1)/25
    close([1-p1-p2+x, p2-x, p1-x, x], diagonal)
    close(144*probs["GG"], both_b_empty)
    return {key: round(float(val),12) for key, val in probs.items()} | {
        "return_given_both_rise": round(float(probs["GG"]/probs["RR"]),12),
        "inferred_both_A_high_given_both_B_empty": round(float(x),12)}


def partner_readout(returned, pieces):
    # Original register order A_left,A_right,C_left,C_right; both C stay isolated until audit.
    source = np.zeros(16)
    source[0b0011], source[0b1100] = np.sqrt([.8,.2])
    rho = np.outer(source, source)
    z = np.kron(np.kron(returned, returned), np.eye(4))
    restored = z @ rho @ z.conj().T
    close(restored*144, rho)
    early = np.zeros((16,16), complex)
    for a,b in itertools.product(pieces, repeat=2):
        k = np.kron(np.kron(a,b), np.eye(4))
        early += k @ rho @ k.conj().T
    close(np.diag(early),np.diag(restored))
    x = np.array([[0.,1.],[1.,0.]])
    witness = np.kron(np.kron(x,x),np.kron(x,x))
    # On the indicated support each site's X_A X_C is just a same-gap exchange.
    observed = [np.trace(witness @ state).real/np.trace(state).real for state in (restored,early)]
    close(observed,[.8,0])
    close(source @ (early*144) @ source,.68)
    return [round(float(v),10) for v in observed]


def calculate():
    upstream = json.loads((HERE.parent/"../archive_2151_2197/2192"/"results.json").read_bytes())
    first_band = upstream["material_bins_odd_gap_in_units_of_half_delta"]["1"]
    theta = math.asin(math.sqrt(float(Fraction(first_band["prep_swap_probability"]))))
    tier = upstream["source_abs_imbalance_0_1_2_3_all_ready"][1]
    rise, good, returned, pieces = one_station_chain(theta)
    low = float(Fraction(first_band["p_cold"]))
    independent = np.kron([1-low,low],[1-low,low])
    shared = [1-low,0,0,low]
    rows = {
        "independent_thermal":event_statistics(independent,(1-low)**2,rise,good),
        "shared_A_fresh_independent_B":event_statistics(shared,(1-low)**2,rise,good),
        "both_shared_as_in_2192":event_statistics(shared,1-low,rise,good)}
    old = upstream["both_local_Bs_rise_given_first_paid_tier_only"]
    assert abs(rows["independent_thermal"]["RR"] -
               float(Fraction(old["product_supplies"]))) < 6e-13
    assert abs(rows["both_shared_as_in_2192"]["RR"] -
               float(Fraction(old["matched_initial_classical_bits_across_stations"]))) < 6e-13
    # A source where the two conditional marginals differ, so an assumed common temperature fails.
    event_statistics([.37,.18,.31,.14],.73,rise,good)
    return {"tier_weight":tier, "local_given_B0_min_rise_eigenvalue":"1/12",
            "two_given_both_B0_uniform_return":"1/144",
            "two_fresh_independent_B_uniform_return_per_armed_tier":"1/225",
            "two_fresh_independent_B_uniform_return_full_source":round(tier/225,14),
            "rows_per_armed_tier":rows,
            "terminal_phase_score_cat_then_early_which_donor_copy":partner_readout(returned,pieces),
            "cat_overlap_after_early_donor_copy_given_good":.68}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = calculate()
    if parser.parse_args().check:
        assert data == json.loads((HERE/"independent_results.json").read_bytes())
        digest = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
        print("2217 paid original donors and exact two-station restoration PASS", digest[:12])
    else:
        print(json.dumps(data,indent=2))
