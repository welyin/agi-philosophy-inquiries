"""A symmetric, internally balanced support can retain the minority-arm index."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def numbers(alpha, nbar, width, half_window):
    normals = np.array([[1,0], [0,1], [-1,0], [0,-1]])
    dimension = 40
    number = np.arange(dimension)
    thermal = (nbar / (1+nbar)) ** number
    thermal /= thermal.sum()
    annihilator = np.diag(np.sqrt(number[1:]), k=1)
    x = (annihilator + annihilator.T) / math.sqrt(2)
    eigen, u = np.linalg.eigh(x)
    displacements = {
        v:(u*np.exp(1j*math.sqrt(2)*alpha*v*eigen)) @ u.T for v in (-1,0,1)
    }
    def factor(m, n):
        lhs, rhs = displacements[m], displacements[n]
        return np.dot(thermal, np.diag(rhs.conj().T @ lhs))
    gram = np.array([[factor(v[0],w[0])*factor(v[1],w[1])
                      for w in normals] for v in normals])
    gamma = math.exp(-(2*nbar+1)*alpha**2)
    exact = np.exp(-(2*nbar+1)*alpha**2
                   * ((normals[:, None, :]-normals[None, :, :])**2).sum(axis=-1)/2)
    assert np.allclose(gram,exact,atol=2e-11, rtol=0)
    energy = np.dot(number, abs(displacements[1])**2 @ thermal) - np.dot(number,thermal)
    assert abs(energy-alpha**2)<1e-11
    assert abs(gram.real.mean() - (1+gamma)**2/4) < 1e-11
    assert np.allclose(exact,np.roll(exact,(1,1),(0,1)))
    angles=2*np.pi*np.array([0,264,528,793])/1057
    ring=np.column_stack((np.cos(angles),np.sin(angles)))
    four_sum=ring.sum(axis=0)
    hole=four_sum-ring
    ring_gram=np.exp(-(2*nbar+1)*alpha**2*((ring[:,None]-ring[None,:])**2).sum(axis=-1)/2)
    assert np.allclose(hole-four_sum,-ring)
    return {
        "actual_1057_ring": {"addresses":[0,264,528,793],
            "four_vector_norm":round(float(np.linalg.norm(four_sum)),12),
            "without_compensation_t3_gain_min_max":
                [round(float(a),12) for a in [alpha**2*(hole**2).sum(axis=1).min(),
                                              alpha**2*(hole**2).sum(axis=1).max()]],
            "old_bell_ceiling_each_t":round(float(ring_gram.mean()),12)},
        "parameters":{"alpha":alpha,"mean_thermal_occupation_each":nbar,
                      "x_bin_width":width,"x_two_axis_half_window":half_window},
        "pointer_norm_one_arm":1,
        "mean_frame_gain_hbar_omega_fixed_t":round(alpha**2,12),
        "neighbor_visibility":round(gamma,12),
        "opposite_visibility":round(gamma**2,12),
        "best_old_bell_without_support":round((1+gamma)**2/4,12),
        "two_good_t_probability_in_L4F1":.5,
        "eraser_success_given_good_t":round(math.erf(half_window/math.sqrt(2*nbar+1))**2,12),
        "eraser_fidelity_given_accepted":round(math.cos(alpha*width)**2,12),
        "eraser_good_t_and_quadrature_accepted_in_L4F1":
          round(.5*math.erf(half_window/math.sqrt(2*nbar+1))**2,12),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    audit=parser.parse_args().check
    data=numbers(.75,.5,.2,3.)
    serial=json.dumps(data,indent=2,sort_keys=True)+"\n"
    target=HERE/"independent_results.json"
    if audit:
        assert json.loads(target.read_bytes())==data
    else:
        target.write_bytes(serial.encode())
    print(hashlib.sha256(serial.encode()).hexdigest()[:12])
