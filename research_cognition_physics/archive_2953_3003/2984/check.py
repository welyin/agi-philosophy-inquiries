"""Four-site spinful ring. Resolve spin populations, doublons and oriented four-hop paths."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def masks(count):
    return [sum(1 << x for x in sites) for sites in itertools.combinations(range(4), count)]


def doublons(configuration):
    return (configuration[0] & configuration[1]).bit_count()


def site_order_sign(up, down):
    inversions = sum((up >> (j+1)).bit_count() for j in range(4) if down & (1 << j))
    return (-1)**inversions


def ring(up, down, hopping, interaction, charge_phase, spin_angle, extra=0.0):
    basis = [(u, d) for u, d in itertools.product(masks(up), masks(down))
             if interaction is not None or not (u & d)]
    address = {state: index for index, state in enumerate(basis)}
    forward = np.zeros((len(basis), len(basis)), complex)
    for col, state in enumerate(basis):
        for species, occupied in enumerate(state):
            for site in range(4):
                after = (site+1) % 4
                if not occupied & (1 << site) or occupied & (1 << after):
                    continue
                moved = list(state)
                moved[species] = occupied ^ (1 << site) ^ (1 << after)
                target = tuple(moved)
                if target not in address:
                    continue
                boundary = site == 3
                sign = (-1)**(occupied.bit_count()-1) if boundary else 1
                angle = charge_phase+(2*species-1)*spin_angle/2 if boundary else 0
                forward[address[target], col] -= sign*hopping*np.exp(1j*angle)
        if extra and (up+down == 4) and not doublons(state):
            shifted = tuple(((v << 1) & 15) | (v >> 3) for v in state)
            carried_up = (state[0] >> 3) & 1
            phase = charge_phase + (1-2*carried_up)*spin_angle/2
            sign = site_order_sign(*state)*site_order_sign(*shifted)
            forward[address[shifted], col] += extra*sign*np.exp(1j*phase)
    h = forward+forward.conj().T
    if interaction is not None:
        h += np.diag([interaction*doublons(s) for s in basis])
    return basis, h


def observables(sector, j, u, phi, gamma, temperature, extra=0):
    points = []
    for angle in (0, phi):
        basis, h = ring(*sector, j, u, angle, gamma, extra)
        energies, columns = np.linalg.eigh(h)
        relative = np.exp(-(energies-energies[0])/temperature)
        ground_weights = abs(columns[:, 0])**2
        point = dict(ground=energies[0], next_gap=(energies[1]-energies[0]
                     if len(energies) > 1 else 0), free=energies[0]-temperature*math.log(sum(relative)),
                     ground_doublons=ground_weights @ [doublons(s) for s in basis])
        if tuple(sector) == (3,1):
            # A local spin flip on site 0 of a fully polarized ring has this basis vector.
            index = basis.index((14,1))
            point["local_spin_flip_weight_in_ground_space"] = float(
                np.sum(abs(columns[index, energies < energies[0]+1.e-9])**2))
            polarized = ring(4, 0, j, u, angle, gamma, extra)[1][0, 0].real
            point["emitted_spin_line"] = polarized-energies[0]
        if tuple(sector) == (2,1):
            seed_basis, seed_h = ring(2, 0, j, u, angle, gamma)
            seed_levels, seed_vectors = np.linalg.eigh(seed_h)
            # The fixed two-up source is separated from the down-spin donor. In the
            # spin-grouped basis c†_{0 down} introduces the even sign (-1)^2.
            injected = np.zeros(len(basis), complex)
            for idx, (up_mask, _) in enumerate(seed_basis):
                if (up_mask,1) in basis:
                    injected[basis.index((up_mask,1))] = seed_vectors[idx,0]
            point["addition_ground_weight"] = float(np.linalg.norm(
                columns[:,energies < energies[0]+1.e-9].conj().T@injected)**2)
            point["three_charge_addition_energy"] = energies[0]-seed_levels[0]
        points.append(point)
    entries = ["ground", "free"]
    if "emitted_spin_line" in points[0]:
        entries.append("emitted_spin_line")
    if "three_charge_addition_energy" in points[0]:
        entries.append("three_charge_addition_energy")
    return dict(zero=points[0], applied=points[1],
                change={key:points[1][key]-points[0][key] for key in entries})


def leading_winding(sector, phi, gamma):
    """Contract four directed hopping steps with resolved virtual doublon numbers."""
    fourth = []
    for angle in (0, phi):
        basis, hop = ring(*sector, 1., 0., angle, gamma)
        d = np.array([doublons(s) for s in basis])
        low, high = np.flatnonzero(d == 0), np.flatnonzero(d > 0)
        entry = hop[np.ix_(low, high)]
        inside = hop[np.ix_(high,high)]
        inv = np.diag(1/d[high])
        quadratic = -entry@inv@entry.conj().T
        eigen, columns = np.linalg.eigh(quadratic)
        assert eigen[1]-eigen[0] > 1.
        fourth.append(-entry@inv@inside@inv@inside@inv@entry.conj().T)
        if angle == 0:
            reference = quadratic
            ground = columns[:,0]
        else:
            np.testing.assert_allclose(reference, quadratic, atol=2.e-14)
    return float(np.vdot(ground,(fourth[1]-fourth[0])@ground).real)


def compute():
    cfg = read(HERE/"inputs.json")
    original = read(HERE/cfg["ring_calibration"])
    spin = read(HERE/cfg["spin_and_repulsion"])
    k = spin["chosen_holdout_K"]
    radius = original["reference_radius"]
    area = 2*math.pi*radius**2/(1+math.sqrt(1-k*radius**2))
    j = original["reference_hopping"]
    u = spin["finite_onsite_U"]
    phi = original["flat_phase"]*area/(math.pi*radius**2)
    gamma = k*area
    t = original["temperatures"][0]
    result = dict(area=area, charge_flux=phi, spin_holonomy=gamma, J=j, U=u, T=t, sectors={})
    for sector in cfg["sectors_up_down"]:
        n = sum(sector)
        label = f"{sector[0]}up_{sector[1]}down"
        base = observables(sector, j, u, phi, gamma, t)
        hard = observables(sector, j, None, phi, gamma, t)
        alt = observables(sector, j, u, phi, gamma, t, cfg["counterterm_coefficient"])
        item = dict(hubbard=base, hard_core=hard, four_body=alt)
        if n == 4:
            assert abs(hard["change"]["ground"]) < 1.e-12
        if n == 3:
            np.testing.assert_allclose(base["change"]["ground"], alt["change"]["ground"])
        if n == 4 and sector[1]:
            coefficient = leading_winding(sector, phi, gamma)
            diag = {str(v):observables(sector, j, v, phi, gamma, t)["change"]["ground"]*v**3/j**4
                    for v in cfg["interaction_diagnostic"]}
            assert abs(diag["128"]-coefficient) < .015*abs(coefficient)
            item.update(leading_flux_coefficient=coefficient, scaled_exact=diag)
        if sector == [4,0]:
            analytic = 2*cfg["counterterm_coefficient"]*(math.cos(phi-gamma/2)-math.cos(gamma/2))
            np.testing.assert_allclose(alt["change"]["ground"],analytic)
        norm = (n*(2*original["max_hopping_calibration_error"]
                    + (j+original["max_hopping_calibration_error"])
                    *(original["max_loop_phase_error"]+spin["spinor_twist_angle_error"]/2)/2)
                + min(sector)*cfg["local_doublon_calibration_halfwidth"]
                + cfg["unmodelled_many_charge_hamiltonian_norm_per_endpoint_if_certified"])
        item["single_endpoint_operator_halfwidth"] = norm
        item["ground_shift_halfwidth"] = 2*(norm+cfg["ground_energy_comparison_halfwidth_per_endpoint"])
        if sector == [2,1]:
            seed_norm = (2*(2*original["max_hopping_calibration_error"]+
                         (j+original["max_hopping_calibration_error"])*
                         (original["max_loop_phase_error"]+spin["spinor_twist_angle_error"]/2)/2)
                         + cfg["unmodelled_many_charge_hamiltonian_norm_per_endpoint_if_certified"])
            item["addition_line_shift_halfwidth"] = 2*(norm+seed_norm+
                cfg["spin_line_readout_halfwidth_per_endpoint"])
        if sector == [3,1]:
            # Both sector endpoints may receive a stray perturbation; the polarized model
            # branch has zero hopping and doublons for every calibrated parameter.
            item["spin_line_shift_halfwidth"] = 2*(norm +
                cfg["unmodelled_many_charge_hamiltonian_norm_per_endpoint_if_certified"]
                + cfg["spin_line_readout_halfwidth_per_endpoint"])
        result["sectors"][label] = item
    return result


def compare(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            compare(actual[key], expected[key])
    else:
        np.testing.assert_allclose(actual,expected,rtol=4.e-9,atol=2.e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write",action="store_true")
    actions.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = compute()
    target = HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    else:
        compare(result,read(target))
        print("2984 real spin seam, finite-U winding, independent sectors and four-body blind spot verified.")

