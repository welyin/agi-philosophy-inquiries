"""A common physical output unitary is invisible to every two-arm comparison."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(4)
X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])
A = [np.kron(Z,np.eye(2)),np.kron(X,X),np.kron(X,Y),np.kron(X,Z)]
G = (A[1]-A[2])/np.sqrt(2)
M = .32
N = 64
CENTRAL_N = 3
THETA = np.pi/6
MODES = np.array([2,3,4])
WEIGHTS = np.array([.1,.8,.1])


def device(angle):
    left = np.cos(angle)*I+1j*np.sin(angle)*G
    return [left@a for a in A]


def bloch(u,p):
    h = M*u[0]
    for gate,angle in zip(u[1:],p):
        h = h+(np.exp(1j*angle)*gate-np.exp(-1j*angle)*gate.conj().T)/(2j)
    return h


def finite_read(u,direction,t):
    # Fold the periodic 3D sector with psi(x,y,z)=psi(x+direction*y).
    # z-momentum is zero and U_z is Hermitian.
    forward = u[1]+(u[2] if direction==1 else -u[2].conj().T)
    trans = np.roll(np.eye(N),-1,axis=0)
    b = np.kron(trans,forward)
    h = np.kron(np.eye(N),M*u[0])+(b-b.conj().T)/(2j)
    evals,eigen = np.linalg.eigh(h)
    spin_e,spin = np.linalg.eigh(u[3])
    initial_internal = spin[:,spin_e>0][:,0]
    packet = np.exp(2j*np.pi*np.outer(np.arange(N),MODES)/N)@np.sqrt(WEIGHTS/N)
    initial = np.kron(packet,initial_internal)
    final = (eigen@(np.exp(-1j*t*evals)*(eigen.conj().T@initial))).reshape(N,4)
    proj = (I+u[3])/2
    return np.sum(abs(final@proj.T)**2).real


def compute():
    p = 2*np.pi*CENTRAL_N/N
    d = np.sqrt(M*M+2*np.sin(p)**2)
    cycles = 4
    t = cycles*np.pi/d
    data = {}
    for label,angle in (("involutions",0),("shared_output",THETA)):
        u = device(angle)
        deviations = []
        for j in range(4):
            np.testing.assert_allclose(u[j].conj().T@u[j],I,atol=1e-14)
            for k in range(j):
                cross = u[j].conj().T@u[k]
                deviations.append(np.linalg.norm(cross-A[j]@A[k],ord=2))
                np.testing.assert_allclose(cross+cross.conj().T,0,atol=1e-14)
        dark = []
        for gate in u:
            amp = (I-gate@gate)/2
            outcome = amp.conj().T@amp
            dark.append(np.linalg.eigvalsh(outcome).real.tolist())
        rows = []
        for sign in (1,-1):
            kv = (p,sign*p,0)
            eig = np.linalg.eigvalsh(bloch(u,kv))
            scale = 1 if sign==1 else np.cos(angle)**2
            halfgap = np.sqrt(M**2+2*scale*np.sin(p)**2)
            np.testing.assert_allclose(eig,[-halfgap,-halfgap,halfgap,halfgap],atol=2e-14)
            dp = np.sqrt(M*M+2*scale*np.sin(2*np.pi*MODES/N)**2)
            pos = finite_read(u,sign,t)
            analytic = WEIGHTS@np.cos(dp*t)**2
            np.testing.assert_allclose(pos,analytic,atol=1e-13)
            rows.append(dict(direction_y_sign=sign, central_interband_gap=2*halfgap,
                             central_positive_probe_probability=np.cos(halfgap*t)**2,
                             finite_packet_positive_probe_probability=pos,
                             positive_branch_rest_derivative=M/halfgap))
        data[label] = dict(max_pair_complex_gram_change=max(deviations),
                           forward_twice_dark_eigenvalues=dark,
                           rest_spectrum=np.linalg.eigvalsh(bloch(u,(0,0,0))).tolist(),
                           diagonal_reads=rows)
    return dict(theta=THETA,mass=M,side=N,mode_numbers=MODES.tolist(),weights=WEIGHTS.tolist(),
                common_read_time=t,full_cycles_on_first_diagonal=cycles,models=data)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=compute()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3618 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
