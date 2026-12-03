"""Two independent 85Rb scattering pairs, a static ruler, and two local swap meters."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2 * math.pi)
MASS = 84.9117897379 * 1.66053906892e-27


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-13)


def state_vector_projector(v):
    return np.outer(v, v.conj())


def swap_matrix(d):
    basis = np.eye(d*d).reshape(d, d, d*d)
    return basis.transpose(1, 0, 2).reshape(d*d, d*d)


def verify_two_boson_readout(d):
    # One particle per path before mixing. The internal label can include motion.
    paths = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    one_particle = np.kron(paths, np.eye(d))
    splitter = np.kron(one_particle, one_particle)
    parity_one = np.diag([1]*d + [-1]*d)
    parity = np.kron(parity_one, parity_one)
    embed = np.empty(((2*d)**2, d*d))
    for a in range(d):
        for b in range(d):
            input_state = np.zeros((2*d, 2*d))
            input_state[a, d+b] = 1/math.sqrt(2)
            input_state[d+b, a] = 1/math.sqrt(2)
            embed[:, a*d+b] = input_state.ravel()
    close(embed.T @ splitter.T @ parity @ splitter @ embed, swap_matrix(d))


def projected_swap(rho_pair, d):
    same_channel = np.repeat([0, 1], d)
    mask = (same_channel[:,None] != same_channel[None,:]).ravel()
    picked = rho_pair[np.ix_(mask, mask)]
    weight = picked.trace().real
    swap = swap_matrix(2*d)[np.ix_(mask, mask)]
    odd = ((weight - np.trace(swap @ picked).real) / (2*weight))
    return weight, odd


def mixed_band_example(freq, gap):
    d = len(freq)
    k = np.sqrt(MASS*H_PLANCK*(freq[None,:]-gap*np.arange(2)[:,None]))/HBAR
    center = d//2
    half_period = math.pi/(k[0,center] - k[1,center])
    v = np.array([1, 2j, 1+1j, -1j, 1, 2-1j], complex)
    w = np.array([1j, 1, -1j, 2+1j, 1-1j, -1], complex)
    rho = (.8*state_vector_projector(v/np.linalg.norm(v))
           + .2*state_vector_projector(w/np.linalg.norm(w)))
    p0 = rho[:d,:d].trace().real
    cross = rho[:d,d:]
    contrast0 = np.sum(abs(cross)**2)/(p0*(1-p0))
    expected = []
    for length in (0, half_period, 2*half_period):
        phase = np.exp(1j*k*length)
        phasor = phase[0,:,None]*phase[1,None,:].conj()
        contrast = np.sum(abs(cross)**2*phasor).real/(p0*(1-p0))
        shifted = phase.ravel()[:,None]*rho*phase.ravel()[None,:].conj()
        weight, odd = projected_swap(np.kron(rho,shifted),d)
        close(weight, 2*p0*(1-p0))
        close(odd, (1-contrast)/2)
        expected.append(odd)
    # The same relative phase is applied to both energy channels under whole-pair waiting.
    wait = 1/(2*gap)
    timephase = np.tile(np.exp(-2j*math.pi*freq*wait),2)
    delayed = timephase[:,None]*rho*timephase[None,:].conj()
    _, odd_wait = projected_swap(np.kron(rho, delayed), d)
    assert odd_wait <= (1-contrast0*math.cos(2*math.pi*float(np.ptp(freq))*wait))/2+1e-12
    return expected, odd_wait


def common_or_independent_record():
    p = .25  # a separate count example, not a measured Rb branch fraction
    waves = [np.array([math.sqrt(1-p), sign*math.sqrt(p)]) for sign in (1,-1)]
    branches = [state_vector_projector(w) for w in waves]
    marginal = sum(branches)/2
    shared = sum(np.kron(rho,rho) for rho in branches)/2
    iid = np.kron(marginal, marginal)
    close(np.trace(shared.reshape(2,2,2,2),axis1=1,axis2=3),marginal)
    close(np.trace(shared.reshape(2,2,2,2),axis1=0,axis2=2),marginal)
    close(np.diag(shared), np.diag(iid))
    both = []
    for prior in (shared, iid):
        original_weight, no_length = projected_swap(prior,1)
        half_period = np.diag([1,-1,1,-1])
        weight, long = projected_swap(half_period@prior@half_period,1)
        close(weight, original_weight)
        both.append([no_length,long])
    close(both,[[0,1],[.5,.5]])
    return original_weight, both


def calculate():
    old = json.loads((HERE.parent / "2210" / "inputs.json").read_bytes())
    gap = old["quadratic_pair_shift_Hz_per_G2"][0]*old["field_G"]**2
    assert gap == 10387.816
    cut = np.array([-1,0,1])*.01*gap + 2*gap
    assert cut[-1] < old["quadratic_pair_shift_Hz_per_G2"][1]*old["field_G"]**2
    k = np.sqrt(MASS*H_PLANCK*(cut[None,:]-gap*np.arange(2)[:,None]))/HBAR
    length = math.pi/(k[0,1]-k[1,1])
    dk_min = k[0,0]-k[1,-1]
    dk_max = k[0,-1]-k[1,0]
    err_k = np.max(abs(k[0]-k[0,1]))+np.max(abs(k[1]-k[1,1]))
    dx = 20e-9
    angle_uncertainty = length*err_k+dx*dk_max
    twice_uncertainty = 2*length*err_k+dx*dk_max
    assert dk_min > 0 and twice_uncertainty < math.pi/2
    initial = .05
    visibility_floor = 1-2*initial
    half_lower = (1+visibility_floor*math.cos(angle_uncertainty))/2
    full_upper = (1-visibility_floor*math.cos(twice_uncertainty))/2
    wait = 1/(2*gap)
    wait_upper = (1-visibility_floor*math.cos(2*math.pi*(cut[-1]-cut[0])*wait))/2
    verify_two_boson_readout(3)
    probs, delay = mixed_band_example(cut, gap)
    example_weight, example_pair = common_or_independent_record()
    def number(x):
        return round(float(x),9)+0.
    return {
        "two_atom_spin_gap_hz":number(gap),
        "prospective_total_relative_energy_over_h_window_Hz":[number(cut[0]),number(cut[-1])],
        "particle_wavenumbers_at_center_per_um":[number(y*1e-6) for y in k[:,1]],
        "total_added_pair_path_half_period_um":number(length*1e6),
        "path_tolerance_nm":number(dx*1e9),
        "max_phase_error_half_period_rad":number(angle_uncertainty),
        "given_zero_length_odd_upper_bound":initial,
        "conditional_half_period_odd_lower":number(half_lower),
        "conditional_full_period_odd_upper":number(full_upper),
        "whole_pair_wait_us":number(wait*1e6),
        "conditional_whole_pair_wait_odd_upper":number(wait_upper),
        "independent_mixed_three_bin_numerical_example": {
            "odd_at_0_half_full":[number(x) for x in probs],
            "odd_after_free_wait":number(delay)},
        "example_branch_probability":.25,
        "exactly_one_conversion_probability_in_counterexample":number(example_weight),
        "conditional_odd_zero_and_half_period_shared_then_independent":example_pair,
        "atom_splitter_reported_87Rb_parity":.90,
        "atom_splitter_reported_87Rb_parity_uncertainty":.04,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = calculate()
    if parser.parse_args().check:
        assert data == json.loads((HERE/"independent_results.json").read_bytes())
        signature = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
        print("2211 independent paired collisions, static path and whole-pair delay PASS", signature[:12])
    else:
        print(json.dumps(data,indent=2))
