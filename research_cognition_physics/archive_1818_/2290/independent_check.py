"""Certify and filter a trimer with two local swap-parity detectors; keep the energy ledger."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def representations():
    eye = np.eye(27)
    axes = eye.reshape(3,3,3,27)
    swaps = [axes.swapaxes(i,j).reshape(27,27) for i,j in ((0,1),(1,2),(2,0))]
    symmetric, antisymmetric = np.zeros_like(eye), np.zeros_like(eye)
    for order in permutations(range(3)):
        op = axes.transpose((*order,3)).reshape(27,27)/6
        sign = (-1)**sum(a>b for i,a in enumerate(order) for b in order[i+1:])
        symmetric += op
        antisymmetric += sign*op
    return swaps, symmetric, antisymmetric


def reduced(rho, missing):
    return np.trace(rho.reshape((3,)*6),axis1=missing,axis2=missing+3).reshape(9,9)


def prepare_ordered_word(swaps, sym, anti):
    """Actual partial exchanges and address phases, before any singlet filter."""
    addresses = np.indices((3, 3, 3)).reshape(3, 27)
    tagged = (addresses == 0).astype(float)
    second_address = (addresses[1] == 2).astype(float)
    word = np.eye(27)[:, np.ravel_multi_index((0, 1, 2), (3, 3, 3))]
    target = np.sqrt(6) * (anti @ word)
    flip = np.eye(3)[[0, 2, 1]]
    flip_all = np.kron(np.kron(flip, flip), flip)
    odd = (np.eye(27) - flip_all) / 2
    np.testing.assert_allclose(odd @ target, target)
    for op in [*swaps, *(np.diag(row) for row in tagged)]:
        np.testing.assert_allclose(op @ flip_all, flip_all @ op)
    assert not np.allclose(np.diag(second_address) @ flip_all, flip_all @ np.diag(second_address))

    def exchange(ket, swap, angle):
        return np.cos(angle) * ket - 1j * np.sin(angle) * (swap @ ket)

    def finish(ket):
        ket = exchange(ket, swaps[0], np.arccos(1/np.sqrt(3)))
        ket = exchange(ket, swaps[1], np.pi/4)
        phases = np.array([-np.pi/4, -np.pi/2, -np.pi]) @ tagged
        return np.exp(1j * phases) * ket

    weak = finish(word)
    ready = np.exp(-0.5j * np.pi * second_address) * exchange(word, swaps[1], np.pi/4)
    np.testing.assert_allclose(ready, np.sqrt(2) * odd @ word, atol=1e-14)
    strong = finish(ready)
    np.testing.assert_allclose(strong, target, atol=1e-14)
    h0 = sum(swaps)
    h321 = sum(j*s for j,s in zip((3, 2, 1), swaps, strict=True))
    def diagnostics(ket):
        return [float(np.vdot(ket, op @ ket).real) for op in (odd, anti, sym, h0, h321)]
    weak_row, strong_row = diagnostics(weak), diagnostics(strong)
    np.testing.assert_allclose(weak_row[:4], [1/2, 1/2, 1/18, -4/3], atol=1e-14)
    np.testing.assert_allclose(strong_row, [1, 1, 0, -3, -6], atol=1e-14)
    np.testing.assert_allclose(diagnostics(word)[3:], [0, 0], atol=1e-14)
    recorded_sectors = tagged * target
    matter_after_tag_copy = recorded_sectors.T @ recorded_sectors
    recorded_fidelity = np.trace(anti @ matter_after_tag_copy)
    np.testing.assert_allclose([np.trace(matter_after_tag_copy), recorded_fidelity], [1, 1/3])
    opportunity = Fraction(81, 16384)
    return {"observables": ["hidden_odd_weight", "singlet_weight", "symmetric_weight",
                            "energy_equal_J", "energy_321_J0"],
            "one_address": np.round(weak_row, 12).tolist(),
            "second_address": np.round(strong_row, 12).tolist(),
            "original_tree_true_singlet_rates": [str(opportunity/2), str(opportunity)],
            "recorded_tag_location_matter_fidelity": round(float(recorded_fidelity), 12),
            "seven_gates_angle_errors_at_most_0.005_fidelity_bound": 1-(7*.005)**2}


def run():
    swaps, sym, anti = representations()
    eye = np.eye(27)
    mixed = eye-sym-anti
    b1,b2 = [(eye-s)/2 for s in swaps[:2]]
    np.testing.assert_allclose(b1@b2@b1, (3*anti+b1)/4, atol=2e-16)
    n = np.sqrt(10)/(16+2*np.sqrt(10))
    branches = [mixed/16, n*anti+n*sym/10+(1-2*n)*mixed/16, (anti+sym/10)/2]
    h0 = sum(swaps)
    beta = np.log(10)/6
    energy, basis = np.linalg.eigh(h0)
    boltzmann = np.exp(-beta*energy)
    gibbs = (basis*(boltzmann/sum(boltzmann)))@basis.T
    np.testing.assert_allclose(branches[1],gibbs,atol=1e-14)
    diagnostics = []
    for rho in branches:
        for site in range(3):
            np.testing.assert_allclose(reduced(rho,site), reduced(branches[0],site),atol=1e-15)
        p1 = np.trace(b1@rho)
        double = np.trace(b2@b1@rho@b1@b2)
        p_a = np.trace(anti@rho)
        np.testing.assert_allclose((4*double-p1)/3,p_a,atol=1e-14)
        diagnostics.append(np.round([p1,double,p_a,np.trace(h0@rho)],12).tolist())
    words = [np.ravel_multi_index(w,(3,3,3)) for w in permutations(range(3))]
    occ = np.diag(np.isin(np.arange(27),words).astype(float))
    s_one = occ @ sym @ occ
    m_one = occ - s_one - anti
    fixed_rows = []
    ref = (4*anti+s_one+2*m_one)/13
    for t in (3/13,4/13,8/13):
        rho = t*anti+(t-3/13)*s_one+(1-2*t+3/13)*m_one/4
        for site in range(3):
            np.testing.assert_allclose(reduced(rho,site),reduced(ref,site),atol=1e-15)
        fixed_rows.append(np.round([np.trace(b1@rho),np.trace(b2@b1@rho@b1@b2),
                                    np.trace(anti@rho),np.trace(h0@rho)],12).tolist())
    boltz = np.exp(-np.log(2)*energy/3)
    thermal_one = occ @ ((basis*boltz)@basis.T) @ occ
    np.testing.assert_allclose(thermal_one/np.trace(thermal_one),ref,atol=1e-14)
    # An arbitrary state has the same measurement identity, including coherence between sectors.
    rng = np.random.default_rng(2290)
    vector = rng.normal(size=(27,4))+1j*rng.normal(size=(27,4))
    vector /= np.linalg.norm(vector)
    p_a = np.linalg.norm(anti@vector)**2
    p1 = np.linalg.norm(b1@vector)**2
    output = b1@vector
    for r in range(1,7):
        output = (b2 if r%2 else b1)@output
        p = np.linalg.norm(output)**2
        np.testing.assert_allclose(p,p_a+(p1-p_a)/4**r,atol=1e-15)
        np.testing.assert_allclose(anti@output,anti@vector,atol=1e-15)
    # Expected energy delivered by an unread first parity test, in the original 27-state space.
    h = sum(j*s for j,s in zip((3,2,1),swaps,strict=True))
    change = (h+swaps[0]@h@swaps[0])/2-h
    np.testing.assert_allclose(np.linalg.norm(change,2),np.sqrt(3)/2,atol=2e-14)
    shift = 6-np.sqrt(3)
    level_tests = []
    for w in (0,shift,shift+.4):
        energies, modes = np.linalg.eigh(h+w*anti)
        ground = modes[:,np.abs(energies-energies[0])<1e-10]
        level_tests.append([round(w,12),ground.shape[1],round(float(np.trace(ground.T@anti@ground)),10)])
    assert [x[1] for x in level_tests] == [1,9,8]
    upstream = Fraction(27,32768)*6
    ready = Fraction(1,6)+(Fraction(1,2)-Fraction(1,6))/4**3
    thermometry = [(1370,90),(554,37),(86.5,4.2)]
    slope = 1.5*1.380649e-23/6.62607015e-34*1e-12  # kHz per nanokelvin
    return {"coherent_preparation_before_filter":prepare_ordered_word(swaps, sym, anti),
            "pair_first_pair_double_trimer_and_energy_for_three_ensembles":diagnostics,
            "original_one_of_each_sector_same_two_body_marginals":fixed_rows,
            "gibbs_beta_times_uniform_exchange":round(float(beta),12),
            "ordered_source_plus_three_more_negative_checks":{"conditional_acceptance":str(ready),
                    "singlet_fidelity_on_acceptance":str(Fraction(1,6)/ready),
                    "full_material_branch_acceptance":str(upstream*ready),
                    "full_material_branch_true_trimer":str(upstream*Fraction(1,6))},
            "max_unread_pair_energy_change_for_J_3_2_1":round(float(np.linalg.norm(change,2)),12),
            "three_body_shift_ground_dimension_and_singlet_weight":level_tests,
            "predicted_temperature_bias_kHz_from_printed_705G_nK_and_thermometry_error":
                    [[t,round(slope*t,6),round(slope*dt,6)] for t,dt in thermometry]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    raw = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if p.parse_args().check:
        if raw!=path.read_bytes():
            raise SystemExit("Changed pair-test or thermometric prediction")
    else:
        path.write_bytes(raw)
    print("2290 independent",sha256(raw).hexdigest()[:12])
