"""Prepare the orientation-invariant joint source and contract the inherited real-axis reader."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DIM = 3


def odd_product(n):
    result = 1
    for k in range(n, 0, -2):
        result *= k
    return result


def spherical_moment(powers):
    if any(k % 2 for k in powers):
        return 0.
    value = Fraction(1, odd_product(sum(powers) + 1))
    for k in powers:
        value *= odd_product(k - 1)
    return float(value)


def omega(n):
    indices = list(itertools.product(range(DIM), repeat=n))
    return np.array([[spherical_moment(tuple((i+j).count(k) for k in range(DIM)))
                      for j in indices] for i in indices])


def source_sectors():
    identity = np.eye(27).reshape((3,)*6)
    sym = sum(identity.transpose(perm+(3,4,5)).reshape(27,27)
              for perm in itertools.permutations(range(3)))/6
    delta = np.eye(3)
    tensors = []
    for v in delta:
        pair = np.einsum("ij,k->ijk",delta,v)
        tensors.append((pair + pair.transpose(0,2,1) + pair.transpose(2,0,1)).ravel()/np.sqrt(15))
    basis = np.asarray(tensors)
    assert np.allclose(basis @ basis.T, np.eye(3))
    sector1 = basis.T @ basis
    sector3 = sym-sector1
    assert np.allclose(sector3 @ sector3, sector3) and np.isclose(sector3.trace(),7)
    return sector1, sector3


def reader(coeff):
    # Two program copies have symmetric indices; polarise the exact action on u,u.
    ket = np.eye(3)
    read = np.zeros((3,3,3,3))
    for i,j in itertools.product(range(3),repeat=2):
        read[:,:,i,j] = np.sqrt(coeff)*(np.outer(ket[i],ket[j])+np.outer(ket[j],ket[i]))/2
    return read.reshape(3,27)


def six_axis_triple():
    phi = (1+np.sqrt(5))/2
    lines = [[0,1,phi],[0,-1,phi],[1,phi,0],[-1,phi,0],[phi,0,1],[phi,0,-1]]
    axes = np.array(lines)/np.sqrt(1+phi**2)
    triples = np.array([np.kron(v,np.kron(v,v)) for v in axes])
    return triples.T @ triples / len(axes)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["pointer"]).read_bytes())
    coeff = float(Fraction(old["successful_business_weight"]))
    heat = cfg["thermal_ground"]
    assert heat == json.loads((HERE/cfg["branch_heat"]).read_bytes())["heat_bath_initial_ground_probability"]
    pair, aligned = omega(2), omega(3)
    one, three = source_sectors()
    assert np.allclose(aligned, one/5+2*three/35)
    filter_op = one + np.sqrt(2/7)*three
    joint = filter_op.T/np.sqrt(27)
    unnormalised = joint @ joint.T
    load = float(np.trace(unnormalised))
    assert np.isclose(load,5/27) and np.allclose(unnormalised/load,aligned)
    perp = (np.kron(np.eye(3),pair)-aligned)/2
    fresh = np.kron(np.eye(3)/3,pair)
    process = reader(coeff)
    states = [aligned, perp, fresh]
    rates = [float(np.trace(process @ s @ process.T)) for s in states]
    assert np.allclose(rates, [coeff,0,coeff/3])
    for s in states:
        assert min(np.linalg.eigvalsh(s)) > -1e-12 and np.isclose(np.trace(s),1)
        parts = s.reshape((3,)*6)
        assert np.allclose(np.trace(parts,axis1=0,axis2=3).reshape(9,9), pair)
    trial = np.array([[.3,.06j,.01],[-.06j,.25,.03],[.01,.03,.45]])
    assert min(np.linalg.eigvalsh(trial))>0
    assert np.allclose(process @ np.kron(trial,pair) @ process.T,
                       coeff*(np.trace(trial)*np.eye(3)+trial+trial.T)/15)
    six = six_axis_triple()
    assert np.allclose(np.trace(six.reshape((3,)*6),axis1=0,axis2=3).reshape(9,9),pair)
    assert np.isclose(np.trace(six@six),13/75) and np.isclose(np.trace(aligned@aligned),1/7)
    def num(x):
        return round(float(x),11)
    return {"symmetric_J1_J3_ranks":[3,7], "symmetric_J1_J3_eigenvalues":["1/5","2/35"],
            "single_sided_prepare_probability_three_loaded_spin1_singlets":num(load),
            "parallel_orthogonal_fresh_given_ready_clicks":[num(v) for v in rates],
            "aligned_positive_heat_per_three_loaded_pairs_ready_reader":num(load*heat*rates[0]),
            "six_half_spin_pairs_plus_ready_reader_source_acceptance":num((3/4)**3*load),
            "eight_half_spin_pairs_including_one_try_pointer_loading_aligned_heat":num((3/4)**4*load*heat*rates[0]),
            "two_independent_triples_swap_expectation_sphere_vs_six":[num(np.trace(s@s)) for s in (aligned,six)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check or path.exists():
        if raw != path.read_bytes():
            raise ValueError("Stored source result differs")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2376",hashlib.sha256(raw).hexdigest()[:12])
