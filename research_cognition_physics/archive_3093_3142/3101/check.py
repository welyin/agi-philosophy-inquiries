"""Weinberg gauge-parameter moments and physical support of a noncollinear hard configuration."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METRIC = np.array([1., -1., -1., -1.])
I4 = np.eye(4)


def dirac():
    o, eye = np.zeros((2, 2)), np.eye(2)
    pauli = [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])]
    time = np.block([[eye, o], [o, -eye]])
    return np.array([time] + [np.block([[o,a],[-a,o]]) for a in pauli])


GAMMA = dirac()


def slash(vector):
    return np.einsum("i,ijk->jk", METRIC*vector, GAMMA)


def polarizations(k):
    axis = k[1:]/k[0]
    reference = np.eye(3)[np.argmin(abs(axis))]
    first = np.cross(axis, reference)
    first /= np.linalg.norm(first)
    return (np.r_[0.,first], np.r_[0., np.cross(axis,first)])


def hard_weight(photons, electron, positron):
    # Follow the fermion line from the incoming electron; spin sum over both beams.
    pol = [polarizations(k) for k in photons]
    def amplitude_matrix(vectors):
        vertices = [slash(v) for v in vectors]
        operator = np.zeros((4,4), dtype=complex)
        for perm in itertools.permutations(range(len(photons))):
            mat, internal = I4.copy(), electron.copy()
            for step, slot in enumerate(perm):
                mat = vertices[slot] @ mat
                if step+1 < len(perm):
                    internal = internal - photons[slot]
                    denominator = internal @ (METRIC*internal) - 1.
                    mat = ((slash(internal) + I4)/denominator) @ mat
            operator += mat
        return operator

    def spin_average(vectors):
        mat = amplitude_matrix(vectors)
        adjoint = GAMMA[0] @ mat.conj().T @ GAMMA[0]
        trace = np.trace((slash(positron)-I4) @ mat @ (slash(electron)+I4) @ adjoint) / 4
        assert abs(trace.imag) < 1e-8 and trace.real > -1e-8
        return float(trace.real)

    total = sum(spin_average(vectors) for vectors in itertools.product(*pol))
    ward = max(abs(spin_average([photons[0], *vectors])) for vectors in itertools.product(*pol[1:]))
    assert total > 0.01 and ward < total * 1e-10
    return total


def run():
    d = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))["hard_example"]
    v = d["electron_speed_over_c"]
    e = 1/math.sqrt(1-v*v)
    e_minus, e_plus = np.array([e,0.,0.,e*v]), np.array([e,0.,0.,-e*v])
    total_e = 2*e
    c = math.cos(math.radians(d["small_ray_cone_degree"]))
    s = math.sin(math.radians(d["small_ray_cone_degree"]))
    small = total_e / (3*(1+c))
    large = 3*c*small
    four = [small*np.array([1.,c,s*math.cos(phi),s*math.sin(phi)])
            for phi in np.radians(d["small_ray_azimuths_degree"])]
    four.append(large*np.array([1.,-1.,0.,0.]))
    pair = [e*np.array([1.,1.,0.,0.]), e*np.array([1.,-1.,0.,0.])]
    for event in (pair, four):
        assert np.allclose(np.sum(event,axis=0), e_minus+e_plus)
        assert all(abs(k @ (METRIC*k)) < 1e-12 for k in event)
    z = np.array([k[1]+1j*k[2] for k in four])/large
    n_list = d["soft_helicity_rank_checks"]
    moments = [abs(np.sum(z**n)) for n in n_list]
    ratio = small/large
    delta = d["allowed_missing_photon_energy_fraction_example"] * total_e/large
    assert moments[0]<1e-12 and all(val >= 1-3*ratio**n-1e-14
                                     for n,val in zip(n_list[1:],moments[1:]))
    low = 1-3*ratio**2
    weights = [hard_weight(ev,e_minus,e_plus) for ev in (pair,four)]
    return {
        "incoming_four_vectors_in_electron_mass_units": [e_minus.tolist(),e_plus.tolist()],
        "four_photon_momenta_in_same_units": [k.tolist() for k in four],
        "moment_ranks": n_list, "absolute_normalized_four_photon_moments": [round(float(x),12) for x in moments],
        "analytic_uniform_lower_for_ranks_two_and_up": low,
        "with_declared_unseen_photon_energy_uniform_lower": low-delta**2,
        "unseen_energy_fraction_at_uniform_certificate_boundary": (large/total_e)*math.sqrt(low),
        "positive_Born_spin_averaged_weights_e_m_equal_one_two_then_four": weights,
        "gauge_shifted_two_beam_s2_linear_matrix": [[e-e*v,e+e*v],[e+e*v,e-e*v]],
        "two_beam_s2_determinant_in_electron_mass_units": -4*e**2*v
    }


def close(x, y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    return np.allclose(x,y,rtol=1e-9,atol=1e-11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    options=parser.parse_args()
    record=run()
    file=HERE/"results.json"
    if options.write:
        file.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    elif options.check:
        assert close(record,json.loads(file.read_text(encoding="utf-8")))
        print("3101: moment witness for all s>=3, two-beam couplings and hard QED support checked")
    else:
        print(json.dumps(record,indent=2))
