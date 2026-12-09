"""Fixed transverse exchange: finite real-space rings, spectroscopy and flight."""
import json
import math
import sys
from pathlib import Path

import numpy as np


N, WIND, MASS = 32, 2, .55
DELTA = 2*math.pi*WIND/N
I = np.eye(2)
X = np.array([[0.,1.],[1.,0.]])
Y = np.array([[0.,-1j],[1j,0.]])
Z = np.diag([1.,-1.])
AX, AY, BETA = np.kron(X,X), np.kron(X,Y), np.kron(Z,I)
G = AY @ BETA


def rotation(theta):
    return np.eye(4)*math.cos(theta/2) + G*math.sin(theta/2)


def hamiltonian(mass, h, moving):
    matrix = np.zeros((4*N,4*N),complex)
    for j in range(N):
        k = (j+1)%N
        at, to = slice(4*j,4*j+4), slice(4*k,4*k+4)
        r, s = rotation(j*DELTA), rotation(k*DELTA)
        matrix[at,at] = mass*(r @ BETA @ r.conj().T) + h*AY
        hop = s @ AX @ r.conj().T if moving else AX
        matrix[to,at] = .5j*hop  # forward i/2 yields +sin k on e^(ikj)
        matrix[at,to] = matrix[to,at].conj().T
    return matrix


def observables(H):
    E, V = np.linalg.eigh(H)
    # One charge starts at j=0, prepared as the equal mixture of its four orbitals.
    launch = V[:4].conj().T
    flight = {}
    for t in [1.,2.,4.]:
        U = V @ (np.exp(-1j*t*E)[:,None]*launch)
        P = (np.abs(U.reshape(N,4,4))**2).sum(axis=(1,2))/4
        assert abs(P.sum()-1)<1e-12
        flight[str(t)] = {"at_source":float(P[0]),"one_step_right":float(P[1]),
                          "two_steps_right":float(P[2])}
    return E, {"second_moment":float(np.mean(E**2)), "fourth_moment":float(np.mean(E**4)),
               "lowest_absolute_energy":float(np.min(abs(E))), "propagation":flight}


def compute():
    exchange = (BETA+AY)/math.sqrt(2)
    W = np.zeros((4*N,4*N),complex)
    for j in range(N):
        at = slice(4*j,4*j+4)
        W[at,at] = (-1)**j*exchange @ rotation(j*DELTA).conj().T
    rows = []
    for label, h in [("0",0.),("2pi*2/32",math.sin(4*math.pi/32)),
                     ("tuned arcsin(m)",MASS),("2pi*4/32",math.sin(math.pi/4)),("pi/2",1.)]:
        lab, mov = hamiltonian(MASS,h,False), hamiltonian(MASS,h,True)
        swapped = hamiltonian(h,MASS,False)
        assert np.max(abs(W @ mov @ W.conj().T - swapped))<5e-15
        f, x = observables(lab)
        g, y = observables(mov)
        diff = x["fourth_moment"]-y["fourth_moment"]
        assert abs(diff-2*(MASS*MASS-h*h)*math.sin(DELTA/2)**2)<5e-14
        assert abs(x["second_moment"]-y["second_moment"])<1e-14
        if h==MASS:
            assert np.max(abs(f-g))<2e-14
            for t in x["propagation"]:
                assert abs(x["propagation"][t]["one_step_right"]-y["propagation"][t]["one_step_right"])<2e-14
        rows.append({"ky":label,"sin_ky":h,"lab":x,"moving":y,"fourth_difference":diff})
    uniform = []
    q = 6*math.pi/N
    theta = math.pi/4
    for ky in [-q,0.,q]:
        h = math.sin(ky)
        def upper(angle):
            r = rotation(angle)
            return np.linalg.eigvalsh(math.sin(q)*AX+h*AY+MASS*r@BETA@r.conj().T)[-1]
        E = upper(theta)
        force = -MASS*h*math.cos(theta)/E
        assert abs(force+(upper(theta+1e-5)-upper(theta-1e-5))/2e-5)<1e-10
        uniform.append({"kx":q,"ky":ky,"upper_energy":float(E),"holding_sample_force":force,
                        "group_velocity_y":math.cos(ky)*(h+MASS*math.sin(theta))/E})
    return {"N":N,"winding":WIND,"m":MASS,"uniform_theta_pi_over_4":uniform,
            "winding_ring":rows}


def equals(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equals(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equals(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return bool(np.isclose(a,b,atol=3e-12,rtol=3e-12))


if __name__=="__main__":
    results=compute()
    path=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert equals(results,json.loads(path.read_text(encoding="utf-8")))
        print("3619 independent OK: finite-ring duality, spectral sign, local receiver, and load")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
