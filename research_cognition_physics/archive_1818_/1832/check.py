"""Compare complete number histories, coherent delivery and bounded-time recovery."""

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_bytes())
SWAP = runpy.run_path(str(HERE / SPEC["old_swap"]))["SWAP"]
I = np.eye(2)
N = np.diag([0., 1.])
NB = np.kron(np.kron(I, N), I)
NA = np.kron(np.kron(N, I), I)
TOTAL = NA + NB
S0 = np.kron(SWAP, I)
ZERO = I[:, 0]
LOAD = np.kron(I, np.kron(ZERO, ZERO)[:, None])


def near(x, y):
    np.testing.assert_allclose(x, y, atol=3e-12, rtol=0)


def rotation(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def tag(chi):
    return np.kron(I, np.kron(I-N, I) + np.kron(N, rotation(chi)))


def pulse(h, theta):
    return np.cos(theta)*np.eye(len(h)) - 1j*np.sin(theta)*h


def channel(isometry, rho):
    tensor = (isometry @ rho @ isometry.conj().T).reshape(2, 2, 2, 2, 2, 2)
    return np.einsum("abeare->br", tensor)


def floor_fidelity(eta, real_k):
    curvature = 1 + eta - 2*real_k
    a = min(1., max(0., (1-real_k)/curvature)) if curvature>1e-13 else 0.5
    return (1-a)**2 + eta*a*a + 2*real_k*a*(1-a), a


def check_stream(mark):
    h = mark @ S0 @ mark.conj().T
    near(h@h, np.eye(8))
    near(TOTAL@h, h@TOTAL)
    current = 1j*(h@NB-NB@h)
    j0 = 1j*(S0@NB-NB@S0)
    near(current, mark@j0@mark.conj().T)
    # Multitime instruments are actually applied; compare effects on arbitrary input.
    checks = 0
    for outcomes in itertools.product([0, 1], repeat=3):
        paths = []
        for hand in [S0,h]:
            ket = LOAD
            for dt, val in zip([.21,.39,.72],outcomes):
                q = NB if val else np.eye(8)-NB
                ket = q @ pulse(hand,dt) @ ket
            paths.append(ket)
        near(paths[1], mark @ paths[0])
        near(paths[1].conj().T @ paths[1], paths[0].conj().T @ paths[0])
        checks+=1
    return h, current, checks


def check_holdout(h, theta, eta, k):
    v = pulse(h,theta) @ LOAD
    # Order C,A at the first actual half-SWAP; then C,B at the last one.
    ca = pulse(SWAP,np.pi/4) @ np.kron(ZERO,I[:,1])
    cb = (np.kron(I,v) @ ca).reshape(2,2,2,2)
    density = np.einsum("cabe,daqe->cbdq",cb,cb.conj()).reshape(4,4)
    final = pulse(SWAP,np.pi/4)
    probability = np.trace(np.kron(N,I) @ final @ density @ final.conj().T).real
    near(probability,(1+eta+2*k.real)/4)
    return probability


def check_channel(h, current, theta, mu):
    v = pulse(h,theta) @ LOAD
    eta = np.sin(theta)**2
    k = -1j*np.exp(1j*theta)*np.sin(theta)*mu
    near(v.conj().T@NB@v,eta*N)
    near(v.conj().T@current@v,np.sin(2*theta)*N)
    for i,j in itertools.product(range(2), repeat=2):
        rho = np.outer(I[:,i],I[:,j])
        expected = np.array([[rho[0,0]+(1-eta)*rho[1,1],k.conjugate()*rho[0,1]],
                             [k*rho[1,0],eta*rho[1,1]]])
        near(channel(v,rho),expected)
    floor, a = floor_fidelity(eta,k.real)
    # Explicit entangled (or, at the endpoints, product) worst case.
    psi = np.diag(np.sqrt([1-a,a])).ravel()
    ket = (np.kron(v,I)@psi).reshape(2,2,2,2)
    out = np.einsum("aber,aces->brcs",ket,ket.conj()).reshape(4,4)
    near(psi @ out @ psi,floor)
    fringe = check_holdout(h,theta,eta,k)
    # Prepared after the two calibrations: a nonmaximally entangled input with
    # local phase that cannot be read by counting excitations in either mode.
    local = np.array([[1/3,1j/6],[-1j/6,2/3]])
    values, vectors = np.linalg.eigh(local)
    held = ((vectors*np.sqrt(values))@vectors.conj().T).ravel()
    ket_held = (np.kron(v,I)@held).reshape(2,2,2,2)
    out_held = np.einsum("aber,aces->brcs",ket_held,ket_held.conj()).reshape(4,4)
    measured_k=(4*fringe-1-eta)/2
    prediction=(1+4*eta+4*measured_k)/9+(1-eta)/36
    near(held.conj() @ out_held @ held,prediction)
    return [round(float(x),10) for x in [eta,k.real,fringe,floor,a]]


def run():
    _, blocks = runpy.run_path(str(HERE/SPEC["old_birth"]))["original"]()
    near(np.sqrt(2)*blocks[0],I)
    near(2*blocks[1]@blocks[1],-I)
    old = json.loads((HERE/SPEC["old_geometry"]).read_bytes())
    tau = SPEC["pulse_time"]
    mixed = math.sqrt(float(Fraction(old["squared_mixed_diagonal_time"])))+tau
    direct = math.sqrt(float(Fraction(old["squared_best_direct_diagonal_time"])))
    rows = {}
    histories=0
    for name in SPEC["mark_angles_over_pi"]:
        chi = np.pi*float(Fraction(name))
        h,cur,cases=check_stream(tag(chi))
        histories+=cases
        rows[name]=[check_channel(h,cur,np.pi*frac/2,np.cos(chi))
                    for frac in SPEC["test_slices_over_full_pulse"]]
        for G in SPEC["recovery_energy_in_hbar_per_time"]:
            t=chi/(2*G)
            near(rotation(G*t)@ZERO,rotation(-G*t)@rotation(chi)@ZERO)
            near(rotation(-G*2*t)@rotation(chi)@ZERO,ZERO)
    costs=[]
    for G in SPEC["recovery_energy_in_hbar_per_time"]:
        repaired=mixed+np.pi/(4*G)
        clean=mixed+np.pi/(2*G)
        costs.append({"G_over_hbar":G,"payload_at":round(repaired,10),
                      "original_blank_at":round(clean,10),"earlier_than_direct":bool(repaired<direct)})
    return {"different_mark_charge_histories_checked":histories,
            "rows_eta_Rek_fringe_worst_fidelity_input_occupation":rows,
            "pulse_slices":SPEC["test_slices_over_full_pulse"],
            "direct":round(direct,10),"mixed_before_repair":round(mixed,10),
            "critical_recovery_G_over_hbar":round(np.pi/(4*(direct-mixed)),10),
            "orthogonal_mark_recovery":costs}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"results.json"
    payload=(json.dumps(result,indent=2)+"\n").encode()
    if args.check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit("1832 results differ")
    else:
        with path.open("xb") as handle:
            handle.write(payload)
    print("1832 PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
