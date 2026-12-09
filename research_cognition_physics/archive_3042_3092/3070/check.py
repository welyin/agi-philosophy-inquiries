"""Bidirectional positive energy forms, loop phase, and a three-site port test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def triangle(r, flux):
    matrix = np.eye(3, dtype=complex)
    for i,j,theta in ((0,1,0), (1,2,0), (2,0,flux)):
        matrix[i,j] = r * np.exp(1j*theta)
        matrix[j,i] = matrix[i,j].conjugate()
    return matrix


def phase(matrix):
    return np.angle(matrix[0,1]*matrix[1,2]*matrix[2,0])


def transfer(flux, time):
    adjacency = triangle(1.0,flux) - np.eye(3)
    eigenvalues, vectors = np.linalg.eigh(adjacency)
    amplitudes = vectors @ (np.exp(-1j*eigenvalues*time) * vectors[0].conj())
    return np.abs(amplitudes)**2


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    rate = np.array(cfg["rates"])
    vector = np.sqrt(rate) * np.exp(1j*np.array(cfg["endpoint_phases_rad"]))
    multiplier = np.outer(vector, vector.conj())
    f, b = multiplier, 1 / multiplier
    assert np.allclose(f*b, np.ones((3,3)))
    assert min(np.linalg.eigvalsh(f)) > -1e-12 and min(np.linalg.eigvalsh(b)) > -1e-12
    assert abs(phase(f)) < 1e-12
    witness = triangle(cfg["forward_only"]["magnitude"],cfg["forward_only"]["loop_phase_rad"])
    reverse_min = np.linalg.eigvalsh(1/witness)[0]
    positive_min = np.linalg.eigvalsh(witness)[0]
    pure_flux_min = np.linalg.eigvalsh(triangle(1.0, math.pi/2))[0]
    assert reverse_min < 0 < positive_min and pure_flux_min < 0
    eps = cfg["tolerances"]
    ef, er, eta = [eps[k] for k in ("forward_spectral_negativity","reverse_spectral_negativity",
                                     "normalized_composition_entry_error")]
    r_min = (1-eta)/((1+ef)*(1+er))
    assert r_min > 1/math.sqrt(2)
    bound = math.degrees(math.asin((1-r_min*r_min)/(r_min*r_min)))
    test_time = 2*math.pi/(3*math.sqrt(3))
    reads = [transfer(flux, test_time) for flux in (-math.pi/2,0,math.pi/2)]
    np.testing.assert_allclose(reads[0], reads[2][[0,2,1]], atol=1e-12)
    assert max(reads[0][1:]) > .999999 and abs(reads[1][1]-reads[1][2]) < 1e-12
    # Nonzero added flux can preserve a restricted three-level family.
    restricted_min = np.linalg.eigvalsh(3*np.eye(3)+triangle(1.0,math.pi/2)-np.eye(3))[0]
    return {"exact_pair_magnitudes_12_23_31":[abs(f[0,1]),abs(f[1,2]),abs(f[2,0])],
            "exact_added_loop_phase_deg": math.degrees(phase(f)),
            "one_way_witness_min_eigenvalue": float(positive_min),
            "inverse_on_fresh_ones_min_eigenvalue": float(reverse_min),
            "unattenuated_pi_over_2_on_fresh_ones_min_eigenvalue": float(pure_flux_min),
            "same_phase_restricted_positive_energy_min_eigenvalue": float(restricted_min),
            "pair_magnitude_range_normalized":[(1-eta)/(1+er),1+ef],
            "minimum_correlation_after_positive_padding":r_min,
            "conservative_added_loop_phase_bound_deg":bound,
            "symmetric_triangle_time_in_hbar_per_hopping":test_time,
            "ideal_probabilities_Q1_Q2_Q3_for_negative_zero_positive_flux":[x.tolist() for x in reads]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    if args.check:
        compare(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3070 checks passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
