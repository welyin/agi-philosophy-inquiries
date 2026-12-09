"""Finite-temperature work, one-transition helicity, and conservative drive bounds."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.diag([1., -1.]).astype(complex)


def free_energy(x, beta):
    levels = np.linalg.eigvalsh(SZ+x*SX)
    return -np.logaddexp(-beta*levels[0], -beta*levels[1])/beta


def flip(delta, amplitude, omega, time, orientation):
    field = amplitude*SX + (delta-orientation*omega/2)*SZ
    energies, vectors = np.linalg.eigh(field)
    unitary = (vectors*np.exp(-1j*energies*time)) @ vectors.conj().T
    return float(abs(unitary[0, 1])**2)


def compute():
    beta = .8
    old = json.loads((HERE/"inputs.json").read_text("utf-8"))
    loads = old["load_strengths"]
    c = np.array([[free_energy(x+y,beta)-free_energy(x,beta)
                   -free_energy(y,beta)+free_energy(0,beta) for y in loads] for x in loads])
    chi = math.tanh(beta)
    pground = (1+chi)/2
    # Positive-frequency spectral matrix Sij = pg <g|Oi|e><e|Oj|g>.
    vector = np.array([op[1,0] for op in (SX,SY)])
    spectrum = pground*np.outer(vector, vector.conj())
    assert np.linalg.matrix_rank(spectrum, tol=1e-12) == 1
    assert np.allclose(chi*spectrum.real/pground, np.eye(2)*chi)
    delta, amp, omega, duration = 1., .125, 2., 4*math.pi
    flips = [flip(delta,amp,omega,duration,hand) for hand in (+1,-1)]
    energy = [2*delta*chi*p for p in flips]

    dlo, dhi = .998, 1.002
    alo, ahi = .12375, .12625
    wlo, whi = 1.996, 2.004
    tlo, thi = duration-.02, duration+.02
    res_detuning = max(abs(dlo-whi/2), abs(dhi-wlo/2))
    phase_error = max(abs(alo*tlo-math.pi/2), abs(math.hypot(ahi,res_detuning)*thi-math.pi/2))
    good = math.cos(phase_error)**2/(1+(res_detuning/alo)**2)
    bad = 1/(1+((dlo+wlo/2)/ahi)**2)
    lower = 2*dlo*math.tanh(.79*dlo)*good
    upper = 2*dhi*math.tanh(.81*dhi)*bad
    # The lower bound remains valid for independent initializations in the declared box.
    # A total error in mean excitation probability per helicity is also included below.
    total_readout_width = 0.02
    contrast = lower-upper-4*dhi*total_readout_width

    kb_over_h = 1.380649e-23/6.62607015e-34
    ej, ec, junction_asymmetry = .30,.83,.22
    delta_ng = .001
    flux_excursion = 4*ec*delta_ng/(junction_asymmetry*ej)
    drive_hz = 2*ec*kb_over_h*delta_ng
    return {
        "scalar_beta":beta,"scalar_isothermal_four_setting_work":c.tolist(),
        "scalar_work_determinant":float(np.linalg.det(c)),
        "transverse_static_susceptibility_eigenvalues":[chi,chi],
        "positive_frequency_spectral_eigenvalues":np.linalg.eigvalsh(spectrum).tolist(),
        "thermal_ground_probability":pground,"flip_probabilities_positive_negative":flips,
        "net_energy_positive_negative":energy,
        "finite_contract":{"bright_flip_min":good,"dark_flip_max":bad,
                           "mean_energy_bright_min":lower,"mean_energy_dark_max":upper,
                           "max_error_in_mean_excited_probability_each_run":total_readout_width,
                           "energy_contrast_min_with_both_readout_errors":contrast},
        "published_CPB_table_and_proposed_drive":{
            "EJ_K":ej,"EC_K":ec,"junction_asymmetry":junction_asymmetry,
            "lower_upper_model_gap_GHz":[2*ej*junction_asymmetry*kb_over_h/1e9,2*ej*kb_over_h/1e9],
            "delta_gate_charge_in_units_e":delta_ng, "balanced_flux_phase_excursion_rad":flux_excursion,
            "drive_amplitude_over_h_MHz":drive_hz/1e6, "ideal_inversion_ns":1e9/(4*drive_hz),
            "reported_T1_ns_about":7, "reported_T2_gate_averaged_ns_about":.5}}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-13,rel_tol=2e-12)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    file=HERE/"independent_results.json"
    values=compute()
    if args.write:
        file.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
    else:
        assert compare(values,json.loads(file.read_text("utf-8")))
    print("3049 independent OK")
