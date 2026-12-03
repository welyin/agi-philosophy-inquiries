"""Finite-program Bell analyzer and the exact octahedral precision frontier."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EYE = np.eye(2)
PAULI = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])
CNOT = np.eye(4)[[0,1,3,2]]
HADAMARD = np.array([[1,1],[1,-1]]) / np.sqrt(2)
ANALYZER = np.kron(HADAMARD, EYE) @ CNOT
BELL = np.array([1,0,0,1]) / np.sqrt(2)


def effect(v):
    return (EYE + np.einsum("j,jab->ab",v,PAULI))/2


def raw(program):
    items = []
    for entry in ANALYZER:
        a = entry.reshape(2,2)
        items.append(a.conj() @ program.T @ a.T)
    assert np.allclose(sum(items), EYE)
    return items


def n1(h):
    return np.linalg.svd(h,compute_uv=False).sum()


def real(value):
    result = round(float(value),10)
    return result if result else 0.


def sharp_axis(axis, sign):
    requested = effect(sign*np.eye(3)[axis])
    outcomes = raw(requested.T)
    # Occupied two-bit words 00,01,10,11 are I,X,Z,Y respectively.
    pair = [1,3,2][axis]
    answer = outcomes[0] + outcomes[pair]
    assert np.allclose(answer, requested)
    return answer


def project(v):
    sorted_abs = sorted(abs(v),reverse=True)
    offsets = [(sum(sorted_abs[:k])-1)/k for k in range(1,4)]
    alpha = max(0.,max(offsets))
    return np.sign(v)*np.maximum(abs(v)-alpha,0)


def check_all_partitions():
    # v(W) depends linearly on the Bloch vector of the transposed program.
    # For each raw subset, model the exact three-dimensional linear map.
    # ||M||_(2->1) = max_sign ||M^T sign||_2.
    maps = []
    for bits in product((0,1),repeat=4):
        matrix = np.zeros((3,3))
        for i in range(3):
            raw_effects = raw(effect(np.eye(3)[i]).T)
            selected = sum(bit * item for bit, item in zip(bits,raw_effects))
            matrix[:,i] = [np.trace(selected @ p).real for p in PAULI]
        cap = max(np.linalg.norm(matrix.T @ sign) for sign in product((-1,1),repeat=3))
        assert abs(cap - [0,np.sqrt(3)/2,1,np.sqrt(3)/2,0][sum(bits)]) < 1.e-12
        maps.append(real(cap))
    return maps


def simulate(request):
    n = np.array(request,dtype=float)
    n /= np.linalg.norm(n)
    closest = project(n)
    assert abs(sum(abs(closest)) - 1) < 1.e-12
    actual = sum(abs(t)*sharp_axis(i,1 if t>=0 else -1) for i,t in enumerate(closest))
    ideal = effect(n)
    delta = actual - ideal
    # Both classical outcomes are kept with the Bell partner.
    state = np.outer(BELL,BELL)
    assemblage = np.kron(EYE,delta) @ state
    unnormalized_difference = np.trace(assemblage.reshape(2,2,2,2),axis1=1,axis2=3)
    assert np.allclose(unnormalized_difference,delta.T/2)
    steering = n1(unnormalized_difference)
    eigenvalues, basis = np.linalg.eigh(delta)
    choice = int(np.argmax(abs(eigenvalues)))
    vector = basis[:,choice]
    hit_difference = abs(vector.conj() @ delta @ vector)
    predicted = np.linalg.norm(n-closest)/2
    assert abs(hit_difference-predicted)<1.e-12 and abs(steering-predicted)<1.e-12
    return {"request_unit_direction":[real(t) for t in n],
            "closest_attainable_response":[real(t) for t in closest],
            "steering_total_trace_distance":real(steering),
            "minimal_measurement_half_diamond":real(hit_difference)}


def calculate(cfg):
    maps = check_all_partitions()
    results = [simulate(n) for n in cfg["directions"]]
    vertex = (1-1/np.sqrt(3))/2
    assert abs(max(t["steering_total_trace_distance"] for t in results)-vertex)<1.e-9
    return {"program_dimension":2,"raw_outcomes":4,"general_unordered_binary_bound":14,
            "actual_unordered_sharp_axes":3,"all_raw_subset_response_caps":maps,
            "most_difficult_direction_error":real(vertex),"tests":results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--write",action="store_true")
    option.add_argument("--check",action="store_true")
    opts = parser.parse_args()
    result = calculate(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8")))
    path = ROOT / "results.json"
    if opts.write:
        with path.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    if json.loads(path.read_text(encoding="utf-8")) != result:
        raise SystemExit("2678 replay differs")
    print("2678 main",hashlib.sha256(path.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
