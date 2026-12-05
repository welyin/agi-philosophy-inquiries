"""Thermal provenance, angular-momentum conservation, finite Sagnac paths."""
from fractions import Fraction
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def exchange(state, left, right, theta):
    """A physical resonant XY contact acts only on the one-excitation doublet."""
    output = {}
    for word, amplitude in state.items():
        if word[left] == word[right]:
            output[word] = output.get(word, 0j) + amplitude
            continue
        other = list(word)
        other[left], other[right] = word[right], word[left]
        other = tuple(other)
        output[word] = output.get(word, 0j) + math.cos(theta) * amplitude
        output[other] = output.get(other, 0j) - 1j * math.sin(theta) * amplitude
    return output


def local_history():
    # Slots L,A,B,C.  B's initial zero is an observed event of probability 4/5.
    first = math.asin(math.sqrt(1 / 6))
    unnormalized = {(1, 0, 0, 1): math.sqrt(.8), (1, 1, 0, 0): math.sqrt(.2)}
    final = exchange(exchange(unnormalized, 0, 1, first), 1, 2, math.pi / 4)
    hit = {word: value for word, value in final.items() if word[2] == 1}
    hit_weight = sum(abs(a)**2 for a in hit.values())
    retained = {word: value / math.sqrt(hit_weight) for word, value in hit.items()}
    donor_empty = sum(abs(a)**2 for word, a in retained.items() if word[0] == 0)
    analyzed = exchange(retained, 0, 3, math.pi / 4)
    phase_hit = sum(abs(a)**2 for w, a in analyzed.items() if w[0] == 0)
    assert abs(hit_weight * .8 - 2/15) < 1e-14
    assert abs(donor_empty - .4) < 1e-14
    assert abs(phase_hit - (.5 + math.sqrt(6)/5)) < 1e-14
    # Apply the same analyzer to each diagonal component with its actual weight.
    dephased_hit = 0
    for word, amplitude in retained.items():
        branch = exchange({word: amplitude}, 0, 3, math.pi / 4)
        dephased_hit += sum(abs(a)**2 for w, a in branch.items() if w[0] == 0)
    assert abs(dephased_hit - .5) < 1e-14
    return phase_hit, dephased_hit


def potential_series(z, eta, terms):
    # Mean of cos(phi)/sqrt(A-2*eta*cos(phi)); positive coefficients.
    A = 1 + eta**2 + z**2
    u = 2 * eta / A
    total = 0
    for n in range(1, terms + 1, 2):
        binomial = math.comb(2*n, n) / 4**n
        even_moment = math.comb(n+1, (n+1)//2) / 2**(n+1)
        total += binomial * even_moment * u**n
    return total / math.sqrt(A), u**(terms+1)/(math.sqrt(A)*(1-u))


def numerical_integral(z, eta, count):
    angles = [2 * math.pi * (n + .5) / count for n in range(count)]
    return math.fsum(math.cos(t)/math.sqrt(1+eta**2+z*z-2*eta*math.cos(t))
                     for t in angles) / count


def rotor_transfer():
    # b+, b-, n+, n-, shuttle m. Units are one B gap and ell*hbar.
    states = list(itertools.product(range(2), range(2), (-1, 0, 1),
                                    (-1, 0, 1), (-1, 0, 1)))

    def pulse(state, sign, station):
        cols = (station, 2+station, 4)
        origin, target = ((1, 0, 0), (0, sign, -sign)) if station == 0 else (
            (1, 0, -sign), (0, -sign, 0))
        local = tuple(state[k] for k in cols)
        if local not in (origin, target):
            return state
        output = list(state)
        for k, value in zip(cols, target if local == origin else origin):
            output[k] = value
        return tuple(output)

    def charges(state):
        x, y, top, bottom, shuttle = state
        return x+y+top**2+bottom**2, top+bottom+shuttle

    for sign in (-1, 1):
        for station in (0, 1):
            images = [pulse(x, sign, station) for x in states]
            assert len(set(images)) == len(states)
            assert all(charges(x) == charges(y) for x, y in zip(states, images))
        ready = (1, 1, 0, 0, 0)
        final = pulse(pulse(ready, sign, 0), sign, 1)
        assert final == (0, 0, sign, -sign, 0)
        assert pulse(pulse(final, sign, 1), sign, 0) == ready
    return len(states)


def geometry(upstream, delta):
    eta = CFG["probe_radius_in_source_radii"]
    a = CFG["source_ring_radius_m"]
    c, G = upstream["c_m_per_s"], upstream["G_SI"]
    hbar = upstream["h_J_s"] / (2 * math.pi)
    coeff, tails = [], []
    for z in CFG["positive_probe_heights_in_source_radii"]:
        near, e1 = potential_series(z-1, eta, CFG["series_highest_power"])
        far, e2 = potential_series(z+1, eta, CFG["series_highest_power"])
        direct = (numerical_integral(z-1, eta, CFG["quadrat_points"]) -
                  numerical_integral(z+1, eta, CFG["quadrat_points"]))
        assert abs(near-far-direct) < 5e-15
        coeff.append(16 * math.pi * eta * (near-far))
        tails.append(16 * math.pi * eta * (e1+e2))
    ratio = coeff[1] / coeff[0]
    Imax = CFG["inertia_upper_example_kg_m2"]
    Lmax = math.sqrt(Imax * delta)
    return {"positive_half_contrast_in_units_G_L_over_a_c4": coeff,
            "ratio_second_over_first": ratio,
            "analytic_series_tail_bounds_excluding_roundoff": tails,
            "ratio_small_loop_limit": ((2**-1.5-10**-1.5)/(1-5**-1.5)),
            "inertia_kg_m2_for_one_hbar": hbar**2 / delta,
            "Jmax_at_example_inertia_kg_m2_per_s": Lmax,
            "bound_one_circuit_s_at_example_inertia": [t*G*Lmax/(a*c**4) for t in coeff],
            "one_hbar_one_circuit_s_at_stated_geometry": [t*G*hbar/(a*c**4) for t in coeff]}


def calculate():
    source = json.loads((HERE / CFG["source_counts"]).read_bytes())
    constants = json.loads((HERE / CFG["source_spectrum"]).read_bytes())
    upstream = source["source_abs_imbalance_0_1_2_3_all_ready"][1]
    b = source["material_bins_odd_gap_in_units_of_half_delta"]["1"]
    phit = Fraction(b["B_up"])
    cold = Fraction(b["p_cold"])
    new_share = (1-cold)*Fraction(b["prep_swap_probability"])/Fraction(b["p_hot"])
    ready = upstream * float(phit**2)
    phase_hit, dephased_hit = local_history()
    assert phit**2 == Fraction(source["both_local_Bs_rise_given_first_paid_tier_only"]["product_supplies"])
    return {"prepared_d1_given_original": upstream,
            "both_B_rose_given_d1": str(phit**2),
            "ready_weight_all_source": ready,
            "orientation_probability_each_all_source": ready / 2,
            "number_of_half_stores_depleted_given_both_B_rose":
                  [str((1-new_share)**2), str(2*new_share*(1-new_share)), str(new_share**2)],
            "both_original_L_depleted_and_ready_all_source": ready * float(new_share**2),
            "rotor_and_shuttle_basis_states_checked_per_orientation": rotor_transfer(),
            "one_station_remaining_L_empty_after_balanced_analyzer":{
                 "coherent_fixed_energy_AC":phase_hit, "dephased_AC":dephased_hit},
            "joint_both_phase_analyzers_accept_given_ready":{
                 "independent_coherent":phase_hit**2, "independent_dephased":dephased_hit**2},
            "geometry": geometry(constants, source["delta_J_from_2191_model_only"])}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return float(format(x, ".12g")) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = clean(calculate())
    if parser.parse_args().check:
        assert result == json.loads((HERE / "results.json").read_bytes())
        print("2216 verified thermal records, provenance interference and two finite optical loops.")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
