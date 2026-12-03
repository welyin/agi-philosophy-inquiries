"""Spin-one director material, two physical exchange signs, scalar readout."""
import hashlib
import json
from math import pi, sqrt
from pathlib import Path
import sys

import numpy as np


def projector(vector):
    return np.outer(vector,vector.conj())


identity = np.eye(9)
swap = identity.reshape(3,3,9).transpose(1,0,2).reshape(9,9)
zero = projector(np.eye(3).reshape(-1)/sqrt(3))
one = (identity-swap)/2
two = identity-zero-one
sectors = [zero,one,two]
spin_product = swap-3*zero
basis = np.eye(3)
spin = np.array([1j*np.array([np.cross(e,v) for v in basis]).T for e in basis])


def reduced(unitary,u,v):
    m = (unitary @ np.kron(u,v)).reshape(3,3)
    return m@m.conj().T


def sector_dwell(phases):
    return sum(z*p for z,p in zip(phases,sectors))


def independent_axes_readout(phases):
    forward = sector_dwell(phases)
    backward = forward.conj().T
    f = np.imag(phases[1]*phases[2].conj()+2*phases[1]*phases[0].conj())/3
    probs = np.zeros((2,3))
    u = basis[2]
    # Every integrand after projection depends only on t, and is even degree <=4.
    nodes,weights = np.polynomial.legendre.leggauss(8)
    for t,w in zip(nodes,weights):
        v = np.array([sqrt(1-t*t),0.,t])
        p = reduced(forward,u,v)
        m = reduced(backward,u,v)
        vec = np.trace(spin@p,axis1=1,axis2=2).real
        assert np.allclose(vec,-f*t*np.cross(u,v))
        assert np.allclose(m,p.conj())
        for i,second in enumerate((p,m)):
            pair = np.kron(p,second)
            probs[i] += w/2*np.array([np.trace(pj@pair).real for pj in sectors])
    contrast = np.array([-1/3,-1/2,5/6])*f*f*(2/15)
    assert np.allclose(probs[0]-probs[1],contrast)
    assert np.isclose(0.5*sum(abs(probs[0]-probs[1])),f*f/9)
    return probs


def leaf_swap(i,j):
    order = list(range(4))
    order[i],order[j] = order[j],order[i]
    return np.eye(16).reshape(2,2,2,2,16).transpose(*order,4).reshape(16,16)


def verify_leaves():
    e = np.eye(4)
    triplet = np.column_stack([(e[:,3]-e[:,0])/sqrt(2),1j*(e[:,0]+e[:,3])/sqrt(2),
                                (e[:,1]+e[:,2])/sqrt(2)])
    code = np.kron(triplet,triplet)
    cross = leaf_swap(1,2)
    h = sum(leaf_swap(i,j)/2-np.eye(16)/4 for i in (0,1) for j in (2,3))
    assert np.allclose(h@code,code@spin_product)
    assert np.allclose(code.conj().T@cross@code,(identity+spin_product)/2)
    e_h, v_h = np.linalg.eigh(h)
    for t in (2*pi/3,4*pi/3):
        whole = (v_h*np.exp(-1j*t*e_h))@v_h.conj().T
        ideal = sector_dwell(np.exp(-1j*t*np.array([-2,-1,1])))
        assert np.allclose(whole@code,code@ideal)
    u, v = basis[2], np.array([.8,0,.6])
    initial = code@np.kron(u,v)
    for a in (.23,pi/4,pi/2):
        raw = np.cos(a)*initial-1j*np.sin(a)*cross@initial
        m = (code.conj().T@raw).reshape(3,3)
        rho_a = m@m.conj().T
        assert np.allclose(np.trace(spin@rho_a,axis1=1,axis2=2),0)
        expected = np.cos(a)**2+np.sin(a)**2*(2+np.dot(u,v)**2)/4
        assert np.isclose(rho_a.trace(),expected)
        local = raw.reshape(4,4)@raw.reshape(4,4).conj().T
        assert all(np.isclose(np.trace(local@triplet@s@triplet.conj().T),0) for s in spin)


def solve():
    verify_leaves()
    bilinear = independent_axes_readout(np.exp(-2j*pi/3*np.array([-2,-1,1])))
    assert np.allclose(bilinear,[[7/30,1/10,2/3],[4/15,3/20,7/12]])
    ideal = independent_axes_readout(np.exp(-1j*pi/4*np.array([1,-1,1])))
    assert np.allclose(ideal,[[1/5,2/15,2/3],[11/45,1/5,5/9]])
    for a,b in ((.12,1.97),(2.5,-.56)):
        independent_axes_readout(np.exp(1j*np.array([a,b,0.])))
    mean_dot = bilinear @ [-2,-1,1]
    assert np.allclose(mean_dot,[.1,-.1])
    assert np.allclose(.25*(1-mean_dot),[9/40,11/40])
    # Cross-check of the independent maximal-spin route in the main proof.
    singlet_22 = two.reshape(3,3,3,3)/sqrt(5)
    ac_bd = singlet_22.transpose(0,2,1,3).reshape(9,9)
    ac = ac_bd@ac_bd.T
    assert np.allclose([np.trace(p@ac) for p in sectors],[5/9,5/12,1/36])
    return {
        "source": "two independent common-axis ancestors; two uses per source; no fresh axes between uses",
        "leaf_contacts": "four equal positive scalar bonds implementing J S_A dot S_B, fixed triplet gaps commute",
        "positive_dwell_times_in_hbar_over_J": ["2pi/3","4pi/3"],
        "maximum_f_squared_over_single_bilinear_dwell": "3/4",
        "maximum_f_squared_over_all_scalar_two_triplet_unitaries": 1,
        "bilinear_forward_forward_J012": ["7/30","1/10","2/3"],
        "bilinear_forward_backward_J012": ["4/15","3/20","7/12"],
        "mean_spin_dot_same_reversed": ["1/10","-1/10"],
        "single_leaf_pair_singlet_same_reversed": ["9/40","11/40"],
        "best_equal_prior_given_two_complete_output_triplets": "13/24",
        "best_equal_prior_given_one_leaf_from_each_output": "21/40",
        "best_equal_prior_over_scalar_unitary_and_its_inverse_given_two_retained_triplets": "5/9",
        "quarter_swap_forward_forward_J012": ["1/5","2/15","2/3"],
        "quarter_swap_forward_backward_J012": ["11/45","1/5","5/9"],
        "only_one_cross_leaf_bond_vector_with_or_without_TT_herald": 0,
        "main_maximal_spin_route_across_pair_J012": ["5/9","5/12","1/36"],
        "measurement_scope": "rotationally invariant material readout; no inversion-asymmetric decay term assumed"
    }


if __name__=="__main__":
    result=(json.dumps(solve(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if sys.argv[1:]==["--check"]:
        assert path.read_bytes()==result
    elif not sys.argv[1:]:
        with path.open("xb") as file:
            file.write(result)
    else:
        raise SystemExit("Usage: independent_check.py [--check]")
    print(hashlib.sha256(result).hexdigest()[:12])
