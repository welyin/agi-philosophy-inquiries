"""Reconstruct the recorded two-arm instrument with four qubits and a finite time reference."""
from itertools import product
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def dicke():
    signs = list(product((0,1),repeat=4))
    emb = np.array([[float(sum(x)==k)/math.sqrt(math.comb(4,k))
                     for k in range(5)] for x in signs])
    hh = np.array([[1.,1.],[1.,-1.]])/math.sqrt(2)
    h4 = np.kron(np.kron(hh,hh),np.kron(hh,hh))
    # Sorting by Jx eigenvalue orders the transformed columns backwards.
    modes = (h4@emb)[:,::-1]
    return emb,modes


def path_coeffs(counts, gain):
    emb, modes = dicke()
    dipole = emb @ np.diag(np.arange(-2,3)/2) @ emb.T
    weak = np.zeros((16,16),complex)
    for left in range(4):
        right = left+1
        transport = np.outer(emb[:,right],emb[:,left])
        weak += 1j*gain*(counts[left]+counts[right])/(2*sum(counts))*(transport-transport.T)
    g, f = modes[:,0], modes[:,2]
    after = f@dipole@modes
    return np.array([after*(modes.T@op@g) for op in (dipole,weak)])


def click(coeff, k, phase, register, assisted=True):
    energies = np.arange(-2,3)
    outer = np.zeros((2,8),complex)
    for j,e in enumerate(energies):
        b = 6-e
        pointer = np.roll(register,k*b) if assisted else register
        outer += coeff[:,j,None]*pointer[None,:]
    plus = np.linalg.norm(outer[0]+np.exp(1j*phase)*outer[1])**2/4
    minus = np.linalg.norm(outer[0]-np.exp(1j*phase)*outer[1])**2/4
    # All paths have the same total starting energy; its common phase drops out.
    return np.array([plus,minus,1-plus-minus])


def run(cfg):
    candidate = cfg["candidate_source_counts"]
    alternate = cfg["competitor_source_counts"]
    loc = np.eye(8)[0]
    coherent = np.exp(-2j*np.pi*np.arange(8)/8)/np.sqrt(8)
    trained = path_coeffs(candidate,1)
    ref = click(trained,4,np.pi/2,coherent)
    gain = cfg["synthetic_training_raw_plus_minus_probability"]/(ref[0]-ref[1])
    outputs = {}
    for name,counts in [("split",candidate),("redistributed",alternate)]:
        paths = path_coeffs(counts,gain)
        assert np.max(abs(paths[:,::2]))<1e-14
        samples = []
        for k in [4,2,1]:
            for phase in [0,np.pi/2]:
                coh = click(paths,k,phase,coherent)
                passive = click(paths,k,phase,coherent,False)
                localized = click(paths,k,phase,loc)
                assert np.min([coh,passive,localized]) > -1e-13
                samples.append({"clock_steps":k,"phase_over_pi":phase/np.pi,
                                "coherent_ports":coh.tolist(),"passive_ports":passive.tolist(),
                                "localized_clock_ports":localized.tolist()})
        # Visibility of a privately prepared reference. A localized register gives
        # half weight to odd Fourier indices and keeps a record of which battery energy occurred.
        for ell in range(8):
            ref = np.exp(-2j*np.pi*ell*np.arange(8)/8)/np.sqrt(8)
            v=click(paths,2,np.pi/2,ref)
            target=samples[3 if ell%2 else 1]["coherent_ports"]
            assert np.allclose(v,target)
        assert np.allclose(samples[3]["localized_clock_ports"],
                           (np.array(samples[1]["coherent_ports"])+samples[3]["coherent_ports"])/2)
        outputs[name]=samples
    gap=abs(np.diff([r[3]["coherent_ports"][0]-r[3]["coherent_ports"][1]
                     for r in outputs.values()])[0])
    return {"gain":gain,"raw_interference_gap_with_coherent_clock":gap,
            "raw_gap_with_localized_clock":gap/2,"raw_gap_if_no_controlled_translations":0.0,
            "paths":outputs}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else: assert np.isclose(a,b,rtol=2e-11,atol=2e-13),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"independent_results.json"
    if ap.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        compare(result,json.loads(path.read_bytes()))
        print("2928 independent four-spin and finite-clock checks passed.")
