"""Read the original ladder, equilibrate by two resonant plaquette contacts, and test area-entropy identifications."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rounded(number):
    return round(float(number), 10)


def probabilities(energies, beta):
    levels = np.asarray(energies, dtype=float)
    log_weights = -beta * (levels - levels.min())
    weights = np.exp(log_weights)
    return weights / weights.sum()


def entropy(prob):
    return -float(np.dot(prob, np.log(prob)))


def previous_material():
    data = json.loads((HERE.parent / "../archive_2561_2595/2595/results.json").read_text(encoding="utf-8"))
    rows = sorted(data["rows"], key=lambda row: row["successful_step_heat_debit_Delta"])
    costs = np.array([row["successful_step_heat_debit_Delta"] for row in rows])
    assert costs.tolist() == [2, 4, 4]
    return costs, rows


def finite_contacts(slopes, beta, steps, cycles, reverse=False):
    positions = np.linspace(float(reverse), float(not reverse), steps+1)
    energy = lambda k: k*k + k*slopes
    state = probabilities(energy(positions[0]), beta)
    initial = state.copy()
    work = 0.0
    heat = 0.0
    exact_work = 0.0
    for k0, k1 in zip(positions, positions[1:]):
        e0, e1 = energy(k0), energy(k1)
        work += np.dot(state, e1-e0)
        exact_work += np.dot(probabilities(e0, beta), e1-e0)
        excited = 1 / (1 + math.exp(beta*2*k1))
        for _ in range(cycles):
            for high in (1, 2):
                pair_weight = state[0] + state[high]
                before = state[high]
                state[0] = (1-excited) * pair_weight
                state[high] = excited * pair_weight
                heat += (state[high] - before) * (e1[high]-e1[0])
    e0, e1 = energy(positions[0]), energy(positions[-1])
    final = probabilities(e1, beta)
    du = np.dot(state, e1) - np.dot(initial, e0)
    du_ideal = np.dot(final, e1) - np.dot(initial, e0)
    d_entropy = entropy(final)-entropy(initial)
    production = d_entropy-beta*(du_ideal-exact_work)
    assert 0 <= production <= beta**2/(2*steps)+1e-12
    assert abs(work+heat-du) < 1e-11
    tolerance = beta**2/(2*steps)+4*beta*(0.75**cycles)
    assert abs(d_entropy-beta*heat) <= tolerance
    return {"heat_into_material": rounded(heat), "external_work": rounded(work),
            "change_in_internal_energy":rounded(du),
            "target_entropy_change_in_kB": rounded(d_entropy),
            "entropy_minus_beta_heat_bound":rounded(tolerance),
            "copies_of_resonant_bath_qubits":2*steps*cycles,
            "total_variation_to_final_Gibbs":rounded(np.abs(state-final).sum()/2),
            "final":state.tolist()}


def plateau(beta, costs):
    pop = probabilities(costs, beta)
    area_base = entropy(pop) - math.log(3)
    spin0 = entropy(probabilities([0,40], beta))
    spin1 = math.log(2)
    full = area_base+spin1-spin0
    # The four true spin configurations have even (zero energy) or odd parity (8 Delta).
    spin_two = entropy(probabilities([0,8,8,0], beta))
    with_bond = 2*area_base+spin_two-2*spin0
    return {"original_material": rounded(area_base),"one_releasable_marker": rounded(full),
            "two_independent":rounded(2*full),"two_with_contact":rounded(with_bond),
            "contact_loss":rounded(2*full-with_bond),
            "odd_probability_after_contact":rounded(1/(1+math.exp(8*beta)))}


def run():
    beta = math.log(2)
    costs, rows = previous_material()
    low, high, other = rows
    for row in (high,other):
        # One plaquette reverses one upper and one lower horizontal occupation.
        changes = [i for i,(x,y) in enumerate(zip(low["upper_occupation"],row["upper_occupation"])) if x!=y]
        bottom = [i for i,(x,y) in enumerate(zip(low["bottom_signed_field"],row["bottom_signed_field"])) if x!=y]
        assert len(changes)==1 and changes==bottom
    final = probabilities(costs, beta)
    initial = np.full(3,1/3)
    forward = {int(d):float(initial[costs==d].sum()) for d in set(costs)}
    reverse = {int(d):float(final[costs==d].sum()) for d in set(costs)}
    free_work = -math.log(sum(p*math.exp(-beta*d) for d,p in forward.items()))/beta
    for d,p in forward.items():
        assert abs(p/reverse[d]-math.exp(beta*(d-free_work))) < 1e-12
    assert np.allclose(final,[2/3,1/6,1/6])
    ds = entropy(final)-entropy(initial)
    assert abs(ds+math.log(2)/3)<1e-12 and abs(free_work-3)<1e-12
    # Find original, named 48-tick return column, not a newly fitted transfer function.
    echoes = np.array([row["echo_given_step"] for row in rows],dtype=float)
    forward_contact = finite_contacts(costs-1, beta, 32, 32)
    reverse_contact = finite_contacts(costs-1, beta, 32, 32, reverse=True)
    finite_echo = float(np.dot(forward_contact.pop("final"),echoes))
    reverse_contact.pop("final")
    assert abs(finite_echo-float(final@echoes)) <= (0.75**32)+1e-12
    betas = [0.2,0.25,0.3]
    bound = 0.3**2/2 + 9*math.exp(-8)
    construction = {str(b):plateau(b,costs) for b in betas}
    for record in construction.values():
        assert math.log(2)-bound <= record["one_releasable_marker"] <= math.log(2)
    # Restricted unequal-rank spectra satisfy the criterion even with two distinct energies.
    ref = np.array([0,3])
    opening = np.repeat(ref+2, 2)
    for b in [.01,.17,.45,1.0,3.2]:
        assert abs(entropy(probabilities(opening,b))-entropy(probabilities(ref,b))-math.log(2))<1e-12
    # Exact equal increments across a shared temperature interval impose dimension ratios.
    ranks = [4]
    while (ranks[-1]*3) % 2 == 0:
        ranks.append(ranks[-1]*3//2)
    assert ranks == [4,6,9]
    binary_steps = (1024//3).bit_length()-1
    assert 3*2**binary_steps <= 1024 < 3*2**(binary_steps+1)
    return {"old_upper_fields":[row["upper_occupation"] for row in rows],
            "geometry_read_separately":{"lengths_in_ell":[50,55],"area_increment_in_b_times_ell":5},
            "three_halves_rank_chain_from_four":ranks,"binary_steps_with_initial_three_and_capacity_1024":binary_steps,
            "beta_Delta":rounded(beta),"forced_step_work_gaps_in_Delta":costs.tolist(),
            "sudden_forward":{str(k):rounded(v) for k,v in sorted(forward.items())},
            "sudden_reverse":{str(k):rounded(v) for k,v in sorted(reverse.items())},
            "work_from_histograms":rounded(free_work),"equilibrium_delta_U":rounded(final@costs),
            "entropy_change_in_kB":rounded(ds),"reversible_heat_in_Delta":rounded(ds/beta),
            "equilibrium_echo":rounded(final@echoes),"equal_initial_mixture_echo":rounded(initial@echoes),
            "late_echo_from_finite_contacts":rounded(finite_echo),
            "finite_forward":forward_contact,"finite_reverse":reverse_contact,
            "shared_coupling_example":construction,
            "uniform_plateau_loss_bound_in_kB":rounded(bound),
            "scope":"finite equilibrium spectra at fixed real energies, area, access and observer; material cross-section rather than a verified spacetime horizon"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    body = json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    path = HERE / "results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("2602 thermal results changed")
    else:
        path.write_text(body, encoding="utf-8")
    print("2602 primary", hashlib.sha256(body.encode()).hexdigest()[:12])
