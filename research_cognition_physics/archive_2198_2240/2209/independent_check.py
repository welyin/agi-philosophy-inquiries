"""Restricted source and chain readouts, and the published atom--photon state."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def power(matrix, exponent):
    values, vectors = np.linalg.eigh(matrix)
    assert min(values) > 0
    return (vectors * values**exponent) @ vectors.conj().T


def geometric(a, b):
    root = power(a, .5)
    inverse = power(a, -.5)
    return root @ power(inverse @ b @ inverse, .5) @ root


def bounds(a, b):
    sep = 2 * np.trace(geometric(a,b)).real
    whole = 2 * np.linalg.svd(power(a,.5) @ power(b,.5),compute_uv=False).sum()
    return float(sep), float(whole)


def project(v):
    return np.outer(v, v.conj())


def safe_float(x):
    return round(float(x), 9) + 0.


def echo_limit(kappa, visibility):
    return .5 * (1 + math.sqrt(1-(1-kappa*kappa)*visibility*visibility))


def check_echo_attainment(u, v, visibility):
    z = math.sqrt(1-visibility**2)
    achieved = 0.
    for sign in (1, -1):
        first_weight = (1 + sign*z) / 2
        acceptance = first_weight*project(u)+(1-first_weight)*project(v)
        eigenvalues, axes = np.linalg.eigh(acceptance)
        optimal = axes[:,-1]
        achieved += np.vdot(optimal, acceptance @ optimal).real/2
        assert eigenvalues[-1] >= eigenvalues[0]
    np.testing.assert_allclose(achieved, echo_limit(abs(np.vdot(u,v)),visibility))


def chain():
    config = json.loads((HERE.parent/"2208"/"inputs.json").read_bytes())
    length = config["prospective_open_sites"]
    states = list(combinations(range(length),2))
    index = {pair:i for i,pair in enumerate(states)}
    diagonal = [int(j == i+1) + .5*(int(i == 0)+int(j == length-1)) for i,j in states]
    generator = np.diag(config["microscopic_anisotropy"] * np.array(diagonal))
    for row,(i,j) in enumerate(states):
        for neighbor in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if neighbor in index:
                generator[row,index[neighbor]] = .5
    np.testing.assert_allclose(generator,generator.T)
    energy, axis = np.linalg.eigh(generator)
    time = config["holdout_time_ms"] / 1000
    angle = time * config["microscopic_exchange_per_hbar_per_second"] * energy
    start = index[tuple(config["initial_sites_zero_based"])]
    wave = axis @ (np.exp(1j*angle) * axis[start].conj())
    occupied = np.array([5 in pair for pair in states])
    p = (abs(wave[occupied])**2).sum()
    kappa = abs(np.vdot(wave,np.where(occupied,-1.,1.)*wave))
    np.testing.assert_allclose(kappa,abs(1-2*p))
    # Exact two-dimensional span; the depolarizing example stays in it.
    u = np.array([1.,0.])
    v = np.array([kappa,math.sqrt(1-kappa*kappa)])
    t = .95
    a, b = [(t*project(w)+(1-t)*np.eye(2)/2)/2 for w in (u,v)]
    sep, all_states = bounds(a,b)
    np.testing.assert_allclose(sep,math.sqrt((1-t*t)/(1-t*t*kappa*kappa)))
    np.testing.assert_allclose(all_states,math.sqrt(1-t*t*(1-kappa*kappa)))
    for w in (0., .3, kappa, .9, 1.):
        check_echo_attainment(u,v,w)
    r = (1+t)/2
    sep_return = echo_limit(kappa,kappa)
    assert kappa>sep and sep_return<r
    return {"dopant_site_zero_based":5, "p_occupied_before_contact":safe_float(p),
            "source_visibility":safe_float(kappa), "chain_code_visibility_t":t,
            "all_conditional_blocks_separable_visibility_cap":safe_float(sep),
            "all_conditional_blocks_physical_visibility_cap":safe_float(all_states),
            "return_probability":safe_float(r),
            "separable_return_cap_at_observed_visibility":safe_float(sep_return),
            "return_excess":safe_float(r-sep_return)}


def published():
    # Lower triangle of Reiserer et al. Extended Data Table 1b (3 decimals).
    table = np.array([[.510,0,0,0],
                      [.059-.020j,.016,0,0],
                      [-.039-.002j,-.005-.019j,.077,0],
                      [.353-.131j,.026-.010j,-.011+.017j,.398]])
    rho = table + table.conj().T - np.diag(table.diagonal())
    trace = rho.trace().real
    rho /= trace
    assert np.min(np.linalg.eigvalsh(rho)) > 0
    a, b, cross = rho[:2,:2], rho[2:,2:], rho[:2,2:]
    v = 2*abs(np.trace(cross))
    sep, all_states = bounds(a,b)
    mean = geometric(a,b)
    imitation_cross = mean * (np.trace(cross)/np.trace(mean))
    imitation = np.block([[a,imitation_cross],[imitation_cross.conj().T,b]])
    partial_t = imitation.reshape(2,2,2,2).transpose(2,1,0,3).reshape(4,4)
    assert min(np.linalg.eigvalsh(imitation)) >= 0
    assert min(np.linalg.eigvalsh(partial_t)) >= 0
    np.testing.assert_allclose(imitation.reshape(2,2,2,2).trace(axis1=1,axis2=3),
                               rho.reshape(2,2,2,2).trace(axis1=1,axis2=3))
    pop = rho.diagonal().real
    x = np.array([[0.,1.],[1.,0.]])
    xx = np.trace(rho @ np.kron(x,x)).real
    m = min(math.sqrt(pop[0]*pop[3]),math.sqrt(pop[1]*pop[2]))
    optimal = np.diag(pop) + m*np.kron(x,x)
    assert min(np.linalg.eigvalsh(optimal)) >= -1e-14
    np.testing.assert_allclose(np.trace(optimal @ np.kron(x,x)),4*m)
    assert v<sep and xx>4*m
    return {"printed_trace":safe_float(trace),"normalized_atomic_visibility":safe_float(v),
            "separable_cap_with_conditional_photon_blocks":safe_float(sep),
            "physical_cap_with_conditional_photon_blocks":safe_float(all_states),
            "simultaneous_XX":safe_float(xx), "separable_XX_cap_from_ZZ_diagonal":safe_float(4*m),
            "rounded_table_normalized_bell_fidelity":safe_float((pop[0]+pop[3])/2 + rho[0,3].real)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out = {"2208_chain_local_phase_challenge":chain(), "2014_atom_photon_table_1b":published()}
    if parser.parse_args().check:
        assert out == json.loads((HERE/"independent_results.json").read_bytes())
        digest = hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()
        print("2209 conditional return, separable imitator and joint photon/atom readout PASS",digest[:12])
    else:
        print(json.dumps(out,indent=2))
