"""Dipole spectroscopy and a fully dynamical one-ring Gauss-sector calculation."""
import argparse
import json
from math import isclose
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def clamped_dipoles(t, frequencies):
    coordinates = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.]])
    shift = np.roll(np.eye(4), 1, axis=0)
    h = -t*(shift + shift.T)
    vals, vecs = np.linalg.eigh(h)
    gaps = vals[1:]-vals[0]
    dipoles = vecs[:,1:].T @ ((coordinates-0.5)*vecs[:,0,None])
    result = {}
    for nu in frequencies:
        alpha = dipoles.T @ ((2*gaps/(gaps**2+nu**2))[:,None]*dipoles)
        assert np.allclose(alpha, np.eye(2)*t/(4*t*t+nu**2))
        result[str(nu)] = float(alpha[0,0])
    return result


def constrained_sector(t, u, cutoff):
    # Total signed step count along the physical walk labels both charge and flux.
    ell = np.arange(-cutoff, cutoff+1)
    turns, corner = np.divmod(ell, 4)
    fluxes = turns[:,None] + (np.arange(4)[None,:] < corner[:,None])
    charge = np.eye(4, dtype=int)[corner] - np.array([1,0,0,0])
    assert not np.any(fluxes-np.roll(fluxes,1,axis=1)+charge)
    for i in range(ell.size-1):
        assert np.array_equal(fluxes[i+1]-fluxes[i], np.eye(4,dtype=int)[corner[i]])
    energy = u*np.sum(fluxes**2, axis=1)/2
    move = np.diag(np.ones(ell.size-1), -1)
    cosine = (np.linalg.matrix_power(move,4) + np.linalg.matrix_power(move.T,4))/2
    return ell, energy, move, cosine


def rotor_report(t, u, cutoff, twist, probe):
    ell, diagonal, move, cosine = constrained_sector(t, u, cutoff)
    h = np.diag(diagonal)-t*(move+move.T)
    vals, modes = np.linalg.eigh(h)
    ground = modes[:,0]
    wilson = ground @ cosine @ ground
    probe_energies = [np.linalg.eigvalsh(h-s*probe*cosine)[0] for s in (1,-1)]
    from_probe = (probe_energies[1]-probe_energies[0])/(2*probe)
    assert abs(wilson-from_probe) < 2e-6
    # Form bound at either severed end. The exterior potential grows with |ell|.
    bound = h.copy()
    bound[0,0] -= t
    bound[-1,-1] -= t
    ext_m, ext_r = divmod(cutoff+1,4)
    ext_min = u*(4*ext_m**2+2*ext_m*ext_r+ext_r)/2 - 2*t
    low = np.linalg.eigvalsh(bound)[:2]
    assert ext_min > low[1] and np.max(vals[:2]-low) < 1e-8
    # Added homogeneous link phases on the dynamical ring act by a unitary on this walk.
    twisted = np.diag(diagonal)-t*(np.exp(1j*twist/4)*move+np.exp(-1j*twist/4)*move.T)
    change = np.exp(1j*ell*twist/4)
    assert np.allclose(twisted, change[:,None]*h*change.conj()[None,:])
    direct_twist = np.linalg.eigvalsh(twisted)[0]-vals[0]
    assert abs(direct_twist) < 1e-11
    return {
        "ground_energy": float(vals[0]),
        "first_gap": float(vals[1]-vals[0]),
        "mean_cos_internal_flux": float(wilson),
        "mean_cos_via_conjugate_source": float(from_probe),
        "probability_on_reference_corner": float(np.sum(ground[(ell%4)==0]**2)),
    }


def evaluate():
    cfg = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    t = cfg["hopping"]
    records = {}
    for ratio in cfg["electric_strengths_over_hopping"]:
        values = [rotor_report(t,t*ratio,cutoff,cfg["static_matter_twist"],
                               t*cfg["cos_flux_probe_strength_over_hopping"])
                  for cutoff in cfg["integer_chain_cutoffs"]]
        assert all(abs(values[0][k]-values[-1][k]) < 2e-8 for k in values[0])
        records[str(ratio)] = values[-1]
    return {
        "one_clamped_ring_alpha_xx": clamped_dipoles(t,[t*x for x in cfg["euclidean_frequencies_over_hopping"]]),
        "isolated_dynamical_neutral_ring_by_u_over_t": records,
    }


def compatible(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(compatible(v,b[k]) for k,v in a.items())
    return isclose(a,b,rel_tol=3e-8,abs_tol=2e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = HERE/"independent_results.json"
    if args.check:
        assert compatible(result, json.loads(path.read_text(encoding="utf-8")))
        print("3281 physical four-link rotor spectrum, Wilson source and dipole susceptibility verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
