"""Independent sign symmetry and metrology checks on the Cs optical lattice."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

BASE = Path(__file__).resolve().parent


def populations(depth_uk, time_us, coherent_reference=False, cutoff=12):
    h = 6.62607015e-34
    mass = 132.90545196 * 1.66053906660e-27
    recoil = h / (2 * mass * (881e-9)**2)
    labels = np.arange(-cutoff, cutoff+1)
    link = -depth_uk * 1e-6 * 1.380649e-23 / (4*h)
    neighbors = np.diag(np.ones(len(labels)-1), 1)
    hz = np.diag(4*recoil*labels**2) + link*(neighbors+neighbors.T)
    energies, u = np.linalg.eigh(hz)
    psi = np.zeros(len(labels), dtype=complex)
    psi[cutoff] = 1
    if coherent_reference:
        psi[cutoff+1] = 1j
        psi /= math.sqrt(2)
    out = u @ (np.exp(-2j*math.pi*energies*time_us*1e-6) * (u.T @ psi))
    return abs(out)**2


def result():
    # Picometers above 880 nm. Keep printed precision.
    observed = [216.4,219.5]
    tensor = [-.237,.473]
    residual = observed[1]-observed[0]-(tensor[1]-tensor[0])
    sign_err, trunc_err = 0., 0.
    for t in [1,3,7,11,14]:
        pos = populations(4.96,t)
        sign_err = max(sign_err,float(np.max(abs(pos-populations(-4.96,t)))))
        trunc_err = max(trunc_err,float(np.max(abs(pos-populations(4.96,t,cutoff=14)[2:-2]))))
    assert sign_err<1e-12 and trunc_err<1e-10
    signed = [float(populations(z,3,True)[13]) for z in (4.96,-4.96)]
    assert abs(signed[0]-signed[1])>.05
    return dict(tensor_only_parallel_pm=observed[0]+tensor[1]-tensor[0],
                heldout_residual_pm=residual,
                uncorrelated_width_pm=math.hypot(.6,.6),
                max_statistical_width_pm=1.2,
                residual_over_two_width_models=[residual/math.hypot(.6,.6),residual/1.2],
                even_mean_pm=sum(x-y for x,y in zip(observed,tensor))/2,
                odd_perpendicular_shift_pm=-residual/2,
                plane_wave_sign_error_rounded=round(sign_err,12),
                cutoff_12_vs_14_error_rounded=round(trunc_err,11),
                prepared_reference_order_1_probabilities_at_3us=signed)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    dest = BASE/'independent_results.json'
    obs = result()
    if args.check:
        saved = json.loads(dest.read_text(encoding='utf8'))
        assert saved.keys()==obs.keys()
        for key in obs:
            assert np.allclose(obs[key],saved[key],atol=2e-10,rtol=2e-10),key
        print('3714 sign symmetry and polarization holdout checked')
    else:
        dest.write_text(json.dumps(obs,indent=2)+'\n',encoding='utf8')
