"""Three adjacent stations can support a paid correlated hop invisible to either pinned calibration."""
import argparse
import hashlib
import json
from math import pi, sqrt
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def evaluate():
    k = sqrt(3/8)
    times = [pi/2, pi, 2*pi]
    rows = []
    spectra, returns = [], []
    for h in (.35j, -.35j):
        H = np.array([[1., k, h.conjugate()], [k, 0., k], [h, k, 1.]])
        energies, vectors = np.linalg.eigh(H)
        preds = []
        origins = []
        for tau in times:
            U = (vectors*np.exp(-1j*tau*energies)) @ vectors.conj().T
            origins.append(np.diag(U))
            preds.append(round(float(abs(U[2,0])**2),11))
        e = np.diag(H).real
        known_cube = sum(e**3) + 3*((e[0]+e[1])*k*k + (e[1]+e[2])*k*k + (e[0]+e[2])*abs(h)**2)
        reconstructed_real = (sum(energies**3)-known_cube)/(6*k*k)
        assert abs(reconstructed_real-h.real)<1e-12
        tau = 1e-4
        U = (vectors*np.exp(-1j*tau*energies)) @ vectors.conj().T
        odd = (abs(U[0,2])**2-abs(U[2,0])**2)/(2*k*k*tau**3)
        assert abs(odd-h.imag) < 1e-7
        rows.append(dict(extra_C_from_A_in_units_of_f=[0, h.imag], all_rates_A_to_C=preds,
                         short_time_odd_coefficient_C_from_A=round(-k*k*h.imag,10)))
        spectra.append(energies)
        returns.append(origins)
    assert np.allclose(spectra[0],spectra[1]) and np.allclose(returns[0],returns[1])
    return dict(propagation_times_in_hbar_over_f=[round(x,10) for x in times],
                same_clamped_single_hopping_strength_over_f=k,
                competing_local_contacts=rows,
                first_stop_difference=round(abs(rows[0]['all_rates_A_to_C'][0]-rows[1]['all_rates_A_to_C'][0]),11))


if __name__ == '__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--check',action='store_true')
    raw=json.dumps(evaluate(),indent=2)+'\n'
    file=HERE/'independent_results.json'
    if args.parse_args().check:
        assert file.read_text(encoding='utf8')==raw
    else:
        file.write_text(raw,encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
