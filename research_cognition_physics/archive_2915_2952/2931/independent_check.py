"""Reflection reduction of a dynamical common source and its energy meter."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = np.tile(np.arange(-2,3),3)
P = np.kron(np.eye(3),np.fliplr(np.eye(5)))
I = np.eye(15)


def chain(v, phi, shift):
    h = np.zeros((15,15),complex)
    for y in range(3):
        for m in range(-2,3):
            j=5*y+m+2
            if m<2:
                h[j+1,j]=np.sqrt(6-m*(m+1))/2*np.exp(1j*(shift+phi*(y==1)))
            if y<2:
                h[j+5,j]=v/np.sqrt(2)
    return h+h.T.conj()


def exp_taylor(matrix):
    count = max(0, int(np.ceil(np.log2(max(1,np.linalg.norm(matrix,np.inf)/.20)))))
    reduced = matrix/(2**count)
    piece = np.eye(matrix.shape[0],dtype=complex)
    acc = piece.copy()
    for j in range(1,20):
        piece=piece@reduced/j
        acc+=piece
    for _ in range(count):
        acc=acc@acc
    return acc


def thermal_energy(blocks,beta):
    weights = [exp_taylor(-beta*x) for x in blocks]
    z = sum(np.trace(w).real for w in weights)
    return [z,sum(np.trace(w@x).real for x,w in zip(blocks,weights))/z]


def run(v,phi,b,kappa):
    # Recover original basis by multiplying spin s, site m by exp(i s kappa m/2).
    base = chain(v,phi,-kappa/2)
    blocks = [base + sign*b*P for sign in (-1,1)]
    state0 = I[:,7]
    incident = blocks[0]
    wave = exp_taylor(-2.3j*incident)@state0
    assert abs(np.vdot(wave,wave)-1)<1e-12
    assert abs(np.vdot(wave,incident@wave)+b)<1e-12
    bare_x=-np.vdot(wave,np.exp(-1j*kappa*M)*(P@wave)).real
    p=(1+bare_x)/2
    orbital = np.vdot(wave,chain(v,0,-kappa/2)@wave).real
    heat=[thermal_energy(blocks,x) for x in (0.4,1.2)]
    return {"source_excitation_probability":p,"empty_receiver_mean_gain":2*b*p,
            "orbital_energy_change":orbital,"switch_work_on_device":orbital+2*b*p,
            "thermal_Z_and_U_beta_0p4_1p2":heat,"isochoric_cold_to_hot_energy":heat[0][1]-heat[1][1],
            "trace_four":sum(np.trace(x@x@x@x).real for x in blocks)}


def calculate():
    # Transcription of the stated independent settings. All energies in horizontal scale.
    b,phi,v=.4,.04,.30
    zero=run(v,phi,b,0)
    quarter=run(v,phi,b,np.pi/2)
    delta=quarter["trace_four"]-zero["trace_four"]
    predicted=40*b*b*(2*(0-1)+np.cos(2*phi-np.pi/2)-np.cos(2*phi))
    assert abs(delta-predicted)<1e-11
    # A positive counterexample to uniqueness inside the homogeneous one-parameter
    # menu. A real (cosine-only) outer-face reading cannot tell kappa from -kappa.
    backward=run(v,phi,b,-np.pi/2)
    sign_gap = quarter["trace_four"]-backward["trace_four"]
    assert abs(sign_gap-80*b*b*np.sin(2*phi))<1e-10
    assert abs(quarter["source_excitation_probability"]-backward["source_excitation_probability"])>.001
    return {"zero":zero,"plus_quarter":quarter,"minus_quarter":backward,
            "signed_trace_four_split_at_equal_outer_cosine":sign_gap}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b): compare(v,w)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--write",action="store_true")
    result=calculate()
    file=HERE/"independent_results.json"
    if ap.parse_args().write:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        compare(result,json.loads(file.read_bytes()))
        print("2931 source-reflection, Gibbs and independent receiver checks passed.")
