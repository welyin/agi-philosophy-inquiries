"""Registered finite loads, free normal modes and a Ramsey clock drawn from that load."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def modes(cfg, stiffness, mixed, support, index):
    d = 2*math.sin(math.pi*index/cfg["cells"])
    mass = cfg["relative_mass_per_unit"]
    inertia = cfg["rotor_inertia_per_unit"]
    matrix = np.zeros((4, 4))
    matrix[:3,:3] = stiffness*d*d/inertia
    matrix[:3,3] = mixed*d/math.sqrt(mass*inertia)
    matrix[3,:3] = matrix[:3,3]
    matrix[3,3] = (support+cfg["neighbor_elasticity_per_unit"]*d*d)/mass
    pair, vectors = np.linalg.eigh(matrix[np.ix_([0,3],[0,3])])
    return np.sqrt(pair), vectors, np.sqrt(np.diag(matrix)[1:3])


def calculate(cfg):
    p = (1+1/math.sqrt(3))/2
    bits = np.array(list(product((0,1),repeat=4)))
    count = bits.sum(axis=1)
    probability = p**count*(1-p)**(4-count)
    pair_law = probability[:8]+probability[::-1][:8]
    batch = cfg["class_batch"]
    quota = np.rint(batch*pair_law).astype(int)
    np.testing.assert_allclose(quota/batch, pair_law)
    assert quota.sum()==batch
    source = np.array(cfg["source_generator"])
    h = cfg["source_h_over_pi"]*math.pi
    charge = bits @ source
    phase = charge*h/4
    basis = np.array([source/np.linalg.norm(source), np.array([0,1,-1,0])/math.sqrt(2),
                      np.array([1,1,1,-3])/math.sqrt(12)])
    np.testing.assert_allclose(basis@basis.T, np.eye(3), atol=1e-14)
    weights = bits @ basis.T
    # Each complementary pair yields exactly the same energy, gradient and Hessian.
    direct_value = probability@np.cos(phase)
    np.testing.assert_allclose(quota@np.cos(phase[:8])/batch, direct_value)
    t = cfg["hopping"]
    carriers = cfg["carriers_per_unit"]
    coeff = cfg["support_repulsion"]
    baseline = cfg["support_bare_attraction"] + 2*t*carriers
    assert math.isclose(baseline,2*coeff)
    excitation = 2*t*carriers*(1-direct_value)
    z = (baseline-excitation)/(2*coeff)
    z0 = baseline/(2*coeff)
    support = 2*coeff*z*z
    stiffness = t*carriers*z/8*(weights.T * (probability*np.cos(phase))) @ weights
    mixed = -t*carriers*z/2*(probability*np.sin(phase)) @ weights
    assert np.max(np.abs(stiffness - np.diag(np.diag(stiffness)))) < 1e-12
    assert np.max(np.abs(mixed[1:])) < 1e-12
    zero = t*carriers*z0/8*(weights.T*probability) @ weights
    assert np.max(np.abs(zero-.5*np.eye(3)))<1e-12
    mass = cfg["relative_mass_per_unit"]
    omega_s = math.sqrt(support/mass)
    omega_s0 = math.sqrt(2*coeff*z0**2/mass)
    rho = abs(mixed[0])/math.sqrt(support*stiffness[0,0])
    assert rho < 1
    results = []
    for n in cfg["mode_indices"]:
        frequencies, vectors, pq = modes(cfg,stiffness,mixed,support,n)
        d = 2*math.sin(math.pi*n/cfg["cells"])
        bare_wave = d*math.sqrt(zero[0,0]/cfg["rotor_inertia_per_unit"])
        if n==cfg["cells"]//4:
            assert math.isclose(bare_wave, math.sqrt((2*coeff+cfg["neighbor_elasticity_per_unit"]*d*d)/mass))
        residues = vectors[0,:]*vectors[1,:]
        entries = {
            "mode":n, "H_support_frequencies_low_high":frequencies.tolist(),
            "H_spectral_weights_low_high":(vectors[0,:]**2).tolist(),
            "signed_support_H_residues_low_high":residues.tolist(),
            "P_Q_frequencies":pq.tolist(),
            "ratios_to_uniform_mechanical_clock_vs_zero_Hlow_Hhigh_P_Q":
                (np.concatenate([frequencies,pq]) / bare_wave * omega_s0/omega_s).tolist(),
            "support_from_initial_H_displacement_mass_normalized":
                [residues @ np.cos(frequencies*time) for time in cfg["transfer_times"]],
        }
        results.append(entries)
    first_mode = modes(cfg,stiffness,mixed,support,1)
    smallest = min(first_mode[0][0], min(first_mode[2]), omega_s)
    # For every nonzero k, the harmonic form dominates (1-rho) times its diagonal part.
    dmin = 2*math.sin(math.pi/cfg["cells"])
    soft_bound = math.sqrt((1-rho)*min(float(min(np.diag(stiffness)))*dmin*dmin/cfg["rotor_inertia_per_unit"],
                                            support/mass))
    assert 0 < soft_bound <= smallest
    rail = cfg["rail_energy_bias"]
    delta = 2*t*z*(1-math.cos(h/2))
    fractions = np.array([(1-p)**2,2*p*(1-p),p*p])
    clock_lines = np.array([rail+delta,rail,rail-delta])
    units = cfg["batches_per_cell_for_clock_bound"]*batch/carriers
    # One removed/additional local branch changes its stress by at most delta and tz.
    reorg = (delta**2/support + (t*z)**2/min(np.diag(stiffness)))/(2*units*(1-rho))
    return {
        "quota_by_representative_bit_strings_0000_through_0111":quota.tolist(),
        "single_joint_pure_state_fidelity_after_forgetting_class":float(pair_law @ pair_law),
        "class_entropy_bits":float(-pair_law @ np.log2(pair_law)),
        "initial_outward_force_per_unit":excitation*z0,
        "z_equilibrium":z, "equilibrium_extension":-math.log(z),
        "source_work_at_equilibrium_per_unit":coeff*(z0*z0-z*z),
        "excess_old_length_over_new_minimum_per_unit":coeff*(z0-z)**2,
        "zero_mechanical_clock":omega_s0,"loaded_mechanical_clock":omega_s,
        "source_H_P_Q_stiffness":np.diag(stiffness).tolist(),
        "mixed_support_H_P_Q":mixed.tolist(),"support_stiffness":support,
        "dimensionless_mixing":rho,"stability_Schur_H":stiffness[0,0]-mixed[0]**2/support,
        "modes":results,"Ramsey_clock_lines":clock_lines.tolist(),
        "clock_spectral_weights_ordinary":fractions.tolist(),
        "clock_spectral_weights_mirror":fractions[::-1].tolist(),
        "ordinary_and_mirror_clock_centroids":[float(fractions@clock_lines),float(fractions[::-1]@clock_lines)],
        "clock_over_vibration_factors_relative_to_zero":(clock_lines/rail*omega_s0/omega_s).tolist(),
        "clock_visible_branch_reorganization_upper_bound":reorg,
        "positive_frequency_lower_bound":soft_bound,
        "zero_phonon_fraction_harmonic_linear_force_lower_bound":math.exp(-reorg/soft_bound),
    }


def check(result, saved):
    if isinstance(result,dict):
        assert result.keys()==saved.keys()
        for k in result:
            check(result[k],saved[k])
    elif isinstance(result,list):
        assert len(result)==len(saved)
        for a,b in zip(result,saved):
            check(a,b)
    else:
        assert math.isclose(result,saved,rel_tol=2e-10,abs_tol=2e-12),(result,saved)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((BASE/"inputs.json").read_text(encoding="utf-8")))
    dest=BASE/"results.json"
    if args.check:
        check(result,json.loads(dest.read_text(encoding="utf-8")))
        print("3356 balanced carriers, propagating modes, clock and recoil verified")
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
