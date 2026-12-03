"""Finite-volume two-fermion transport and a calibrated spatial speed test."""
import argparse
import hashlib
import json
from math import acosh, ceil, cos, exp, factorial, log, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def tail_bound(radius, action):
    if action == 0:
        return 0.0 if radius else 1.0
    if radius <= 2*action:
        return 1.0
    return exp(-2*radius*acosh(radius/(2*action))+2*sqrt(radius**2-(2*action)**2))


def minimum_edge_norm(radius, duration, prob):
    left, right = 0.0, radius/(2*duration)
    for _ in range(75):
        middle = (left+right)/2
        if tail_bound(radius, middle*duration)<prob:
            left = middle
        else:
            right = middle
    return (left+right)/2


def evolve(a, pair):
    n, u, j = a["site_count"], a["onsite_energy"], a["single_hopping"]
    r, t, steps = a["read_site"], a["exposure"], a["time_steps"]
    indices = np.diag_indices(n)
    def hamiltonian(psi):
        output = -j*(np.roll(psi,-1,0)+np.roll(psi,1,0)+
                     np.roll(psi,-1,1)+np.roll(psi,1,1))
        diagonal = psi[indices]
        output[indices] += u*diagonal-pair*np.roll(diagonal,1)-np.conj(pair)*np.roll(diagonal,-1)
        return output
    state = np.zeros((n,n),dtype=complex)
    state[0,0] = 1
    centered = hamiltonian(state)-u*state
    variance = np.vdot(centered,centered).real
    third = np.vdot(centered,hamiltonian(centered)-u*centered).real
    assert abs(variance-4*j*j-2*abs(pair)**2)<1e-11
    assert abs(third+4*u*j*j+8*j*j*complex(pair).real)<1e-11
    masks = np.minimum(np.arange(n), n-np.arange(n)) >= r
    dt, order = t/steps, a["taylor_order"]
    for _ in range(steps):
        term, updated = state, state.copy()
        for k in range(1,order+1):
            term = (-1j*dt/k)*hamiltonian(term)
            updated += term
        state = updated
    probs = np.abs(state)**2
    energy = np.vdot(state, hamiltonian(state)).real
    assert abs(probs.sum()-1)<2e-10 and abs(energy-u)<2e-9
    assert np.max(np.abs(state-state.T))<2e-12
    near_difference = float(probs[1,1]-probs[-1,-1])
    if abs(complex(pair).imag)<1e-12:
        assert abs(probs[r,r]-probs[-r,-r])<2e-12 and abs(near_difference)<2e-12
        near_difference = 0.0
    z = dt*(4*abs(j)+abs(u)+2*abs(pair))
    single_step_error = exp(z)*z**(order+1)/factorial(order+1)
    total_error = steps*single_step_error*exp(steps*single_step_error)
    return {"probability_both_at_read_site":float(probs[r,r]),
            "probability_both_at_reflected_site":float(probs[-r,-r]),
            "probability_both_right_minus_left_neighbour":near_difference,
            "source_centered_second_moment":float(variance),
            "source_centered_third_moment":float(third),
            "probability_tag_distance_at_least_read_site":float(probs[masks,:].sum()),
            "total_probability_double_occupancy":float(probs[indices].sum()),
            "conserved_mean_energy_J":float(energy),
            "analytic_arithmetic_free_probability_error_bound":total_error*(2+total_error)}


def finite_single(n,r,t,j):
    momenta = 2*pi*np.arange(n)/n
    psi = np.fft.ifft(np.exp(2j*j*t*np.cos(momenta)))
    return {"one_tag_at_read_site":float(abs(psi[r])**2),
            "one_tag_tail":float(np.sum(abs(psi[np.minimum(np.arange(n),n-np.arange(n))>=r])**2))}


def spectral_double_check(n,r,t,u,j,p):
    """Relative-coordinate Fourier blocks, independent of time stepping."""
    momenta = 2*pi*np.arange(n)/n
    sites = np.arange(n)
    roots = []
    for k in momenta:
        block = np.zeros((n,n),complex)
        block[sites,(sites+1)%n] = -j*(1+np.exp(-1j*k))
        block = block+block.conj().T
        block[0,0] = u-2*(p*np.exp(-1j*k)).real
        energies, vec = np.linalg.eigh(block)
        roots.append(np.dot(abs(vec[0,:])**2,np.exp(-1j*t*energies)))
    amp = np.dot(np.exp(1j*r*momenta),roots)/n
    return float(abs(amp)**2)


def bound_band(k,u,j,p):
    onsite = u-2*p*cos(k)
    energy = sqrt(onsite**2+16*j*j*cos(k/2)**2)
    # These data use onsite>0 everywhere; write only the repulsive branch.
    assert onsite>0
    return energy, (2*p*onsite-4*j*j)*sin(k)/energy


def calculate(a):
    n,r,t = a["site_count"],a["read_site"],a["exposure"]
    u,p,j = a["onsite_energy"],a["pair_hopping"],a["single_hopping"]
    common = tail_bound(r,j*t)
    coarse = tail_bound(r,a["calibration_max_single_hopping"]*a["calibration_max_exposure"])
    other, test = evolve(a,0.0), evolve(a,p)
    single = finite_single(n,r,t,j)
    assert single["one_tag_tail"]<=common and other["probability_tag_distance_at_least_read_site"]<=common
    chance = test["probability_both_at_read_site"]
    assert abs(spectral_double_check(n,r,t,u,j,p)-chance)<2e-13
    phase = pi*a["orientation_phase_rad_over_pi"]
    complex_pair = p*complex(cos(phase),sin(phase))
    directed = evolve(a,complex_pair)
    near_settings = dict(a,exposure=a["orientation_near_exposure"],time_steps=12)
    near = evolve(near_settings,complex_pair)
    assert abs(spectral_double_check(n,r,t,u,j,complex_pair)-directed["probability_both_at_read_site"])<2e-12
    assert abs(spectral_double_check(n,r,t,u,j,complex_pair.conjugate())-directed["probability_both_at_reflected_site"])<2e-12
    total_bias = sum(a[name] for name in ("preparation_trace_distance","readout_probability_bias","declared_absolute_sampling_error"))
    assert chance-total_bias>coarse
    eps = a["declared_absolute_sampling_error"]
    alpha = a["declared_statistical_failure"]
    e,v = bound_band(pi/2,u,j,p)
    return {"one_atom_either_flavour":single, "null_joint_density_model":other,
            "calibrated_pair_contact":test, "null_tail_nominal":common,
            "null_tail_with_clock_and_hopping_errors":coarse,
            "short_range_spectroscopy_expected_energies_J":{
                "local_double":u,"same_phase_neighbours":u-p,"opposite_phase_neighbours":u+p},
            "bound_band_infinite_chain_at_pi_over_two":{"energy_J":e,"velocity_Ja_over_hbar":v},
            "conjugate_contact_holdout":{
                "phase_pi_over_three_plus13":directed["probability_both_at_read_site"],
                "phase_minus_pi_over_three_plus13":directed["probability_both_at_reflected_site"],
                "near_right_minus_left_at_positive_phase":near["probability_both_right_minus_left_neighbour"],
                "near_asymmetry_cubic_coefficient":4*j*j*complex_pair.imag,
                "local_spectral_variance":directed["source_centered_second_moment"],
                "local_spectral_third_central_moment":directed["source_centered_third_moment"]},
            "probability_after_subtracting_declared_errors":chance-total_bias,
            "certified_min_edge_norm_J_after_errors":minimum_edge_norm(r,a["calibration_max_exposure"],chance-total_bias),
            "iid_Hoeffding_shots_one_signal_setting":ceil(log(2/alpha)/(2*eps**2))}


def canonical(x):
    if isinstance(x,dict):
        return {k:canonical(v) for k,v in x.items()}
    if isinstance(x,float):
        return float(format(x,".11g"))
    return x


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=canonical(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    encoded=json.dumps(result,indent=2,sort_keys=True)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf8")!=encoded:
            raise SystemExit("2603 primary recomputation differs")
    else:
        target.write_text(encoded,encoding="utf8")
    print("2603 primary",hashlib.sha256(encoded.encode()).hexdigest()[:12])
