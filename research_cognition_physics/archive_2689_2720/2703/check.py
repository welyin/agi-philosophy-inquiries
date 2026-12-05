"""Test heralded business while retaining both original, unlabelled program stocks."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def unitary(angle):
    return np.diag(np.exp(1j*np.array([angle, -angle])))


def program(angle, copies):
    one = unitary(angle).reshape(-1) / np.sqrt(2)
    state = np.ones(1, dtype=complex)
    for _ in range(copies):
        state = np.kron(state, one)
    return state


def dual_operators(columns):
    matrix = np.column_stack(columns)
    inverse = np.linalg.pinv(matrix)
    assert np.allclose(inverse @ matrix, np.eye(len(columns)))
    return [np.outer(vector, row) for vector, row in zip(columns, inverse)]


def pair_gate_test():
    angles = [-.22, .19]
    states = [program(x, 1) for x in angles]
    oblique = dual_operators(states)
    raw = sum(np.kron(np.kron(a, b), unitary((x+y)/2))
              for x, a in zip(angles, oblique) for y, b in zip(angles, oblique))
    scale = 1/np.linalg.norm(raw, ord=2)
    success = scale*raw
    eig, vec = np.linalg.eigh(np.eye(len(raw)) - success.conj().T @ success)
    failure = (vec*np.sqrt(np.maximum(0, eig))) @ vec.conj().T
    assert np.linalg.norm(failure.conj().T @ failure+success.conj().T @ success-np.eye(len(raw)))<1e-12
    switch = np.eye(4*4).reshape(4,4,4,4).swapaxes(0,1).reshape(16,16)
    assert np.allclose(np.kron(switch, np.eye(2)) @ success @ np.kron(switch,np.eye(2)), success)
    data = np.array([1., 2j, -.5, 1-1j, 3., -.8j])
    data /= np.linalg.norm(data)
    error = 0.
    for x, a in zip(angles, states):
        for y, b in zip(angles, states):
            incoming = np.kron(np.kron(a,b),data)
            output = np.kron(success,np.eye(3)) @ incoming
            correct = scale*np.kron(np.kron(a,b),np.kron(unitary((x+y)/2),np.eye(3)) @ data)
            error = max(error,np.linalg.norm(output-correct))
            assert abs(np.vdot(output,output).real - scale**2)<1e-12
    assert error<1e-12
    return round(float(scale**2),10),round(float(error),12)


def gram_margin(r, phi, p, gamma):
    relative = unitary(phi)
    cross = r*(np.eye(2)-p*gamma*relative)
    diagonal = (1-p)*np.eye(2)
    remainder = np.block([[diagonal,cross],[cross.conj().T,diagonal]])
    return np.linalg.eigvalsh(remainder).min()


def optimal(r,phi):
    c,s=math.cos(phi),math.sin(phi)
    if r<=math.tan(phi/2):
        return 1-r*s
    a=1-r*r
    b=1-r*r*c
    return a/(b+math.sqrt(max(0,b*b-a*a)))


def compute():
    stocks=[]
    for n in range(1,6):
        # Work in the exact orthonormal symmetric occupation basis for this rank table.
        m=n+2
        angles=np.linspace(-.35,.34,m)
        rows=np.array([[math.sqrt(math.comb(n,k))*math.cos(angle)**(n-k)*math.sin(angle)**k
                        for k in range(n+1)] for angle in angles])
        r=int(np.linalg.matrix_rank(rows))
        assert r==n+1 and np.linalg.matrix_rank(rows[:-1])==n+1
        stocks.append({"n":n,"largest_catalogue_with_return":r,"consumption_only_2692":2*n+1})
    tests=[]
    for r,phi in [(math.cos(.3)**n,.15) for n in (1,2,3)]+[(.12,.7),(.4,.7),(.6,.22)]:
        p=optimal(r,phi)
        gamma=min(p,math.cos(phi))/p
        assert abs(gram_margin(r,phi,p,gamma))<2e-14
        above=p+1e-5
        assert gram_margin(r,phi,above,min(above,math.cos(phi))/above)<-1e-7
        below=p-1e-5
        assert gram_margin(r,phi,below,min(below,math.cos(phi))/below)>1e-7
        tests.append({"r":round(r,9),"phi":round(phi,9),"p":round(p,9),"gamma":round(gamma,9)})
    pair_success,pair_error=pair_gate_test()
    limits=[(8*n+1-math.sqrt(16*n+1))/(8*n) for n in (1,2,3,6)]
    for n,limit in zip((1,2,3,6),limits):
        assert abs(optimal(math.cos(.001)**n,.0005)-limit)<1e-5
    return {"round":2703,"stocks":stocks,"two_unknown_sources_common_success":pair_success,
            "two_unknown_sources_joint_material_and_partner_error_12dp":pair_error,
            "two_candidate_gram_optima":tests,"binary_coalescence_limits":[round(x,9) for x in limits]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    path=Path(__file__).with_name("results.json")
    result=compute()
    if check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2703 verified",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
