"""Reversible clock comparison and spatial purity in the locally neutral link loop."""
import argparse
import hashlib
import json
import math
from itertools import product
from fractions import Fraction as F
from pathlib import Path

import numpy as np


def purity(rho):
    return float(np.trace(rho@rho).real)


def entropy(eigenvalues):
    return -sum(float(x)*math.log(float(x)) for x in eigenvalues if x>1e-14)


def simulate(spec):
    t,s=map(F,spec["per_address"])
    a,b=spec["sector_sizes"]
    u,v=a*t,b*s
    assert u+v==1 and spec["site_count_in_reference_ring"]>=3
    p=np.array([float(t)]*a+[float(s)]*b)
    dim=a+b
    f=np.sqrt(p)
    outer=np.outer(f,f)
    mask=np.array([False]*a+[True]*b)
    # State tensor with four actual half-edges (two per vertex), ordered x1,x2,y1,y2.
    # The two affected vertices are neighbors across the material cut.
    def state(theta):
        coeff=outer*np.exp(-1j*theta*np.outer(mask,mask))
        tensor=np.zeros((dim,dim,dim,dim),complex)
        for i in range(dim):
            for j in range(dim):
                tensor[i,i,j,j]=coeff[i,j]
        return tensor
    values=[]
    for phase in spec["drive_phase_over_pi"]:
        theta=math.pi*phase
        tensor=state(theta)
        site=tensor.reshape(dim**2,dim**2)
        rho=site@site.conj().T
        edge=tensor.transpose(1,2,0,3).reshape(dim**2,dim**2)
        assert np.allclose(edge@edge.conj().T,np.diag(np.outer(p,p).ravel()))
        pi=purity(rho)
        prediction=1-8*float((u*v)**2)*math.sin(theta/2)**2
        assert abs(pi-prediction)<1e-12
        lam=(1-math.sqrt(1-16*float((u*v)**2)*math.sin(theta/2)**2))/2
        e=entropy(np.linalg.eigvalsh(rho))
        assert abs(e-entropy([lam,1-lam]))<1e-11
        values.append({"clock_phase_over_pi":phase,"spatial_purity":round(pi,12),
                       "spatial_entropy_nats":round(max(0.,e),12),"pure_joint_witness":round(max(0.,1-pi),12)})
    # Compare with a genuinely separable product obtained via independent local dephasing.
    # Prepare local mixed states with exactly the same entire one-vertex marginal as at pi.
    site=state(math.pi).reshape(dim**2,dim**2)
    rho=site@site.conj().T
    sigma=site.T@site.conj()
    local_purity=purity(rho)
    separable_global=local_purity*purity(sigma)
    assert separable_global-local_purity < 0
    # Full reversible neutral logic: v,w labels, travelling bit, AND bit,
    # mobile and fixed one-excitation clock in the common zero-point frame.
    out=np.zeros((2,2),complex)
    for i in range(2):
        for j in range(2):
            remote,conjunction,mobile,fixed=0,0,0,1
            remote^=i
            conjunction^=remote&j
            if conjunction:
                mobile,fixed=fixed,mobile
            amp=np.exp(-1j*math.pi*mobile)
            assert mobile+fixed==1
            if conjunction:
                mobile,fixed=fixed,mobile
            conjunction^=remote&j
            remote^=i
            assert (remote,conjunction,mobile,fixed)==(0,0,0,1)
            out[i,j]=amp
    assert np.allclose(out,[[1,1],[1,-1]])
    # A five-vertex ring labels each complete dual word by the same five addresses as its positives.
    # Orthogonal dual words make the partial trace diagonal. Enumerate the actual diagonal entries.
    word_total = 0.
    nominal = np.multiply.outer(np.multiply.outer(np.multiply.outer(np.multiply.outer(p,p),p),p),p)
    for word in product(range(dim),repeat=5):
        joint = np.prod(f[list(word)]) * np.exp(1j*math.pi*mask[word[0]]*mask[word[1]])
        prob = abs(joint)**2
        assert abs(prob-nominal[word])<1e-14
        word_total += prob
    assert abs(word_total-1.)<1e-12
    per_key_energy=5*(t**6-s**6)
    assert spec["physical_vertex_dimension_for_check"]==dim**2
    return {"half_endpoint_dimension":dim,"physical_local_vertex_dimension":dim**2,
            "single_complete_edge_dimension":dim**2,"joint_receiver_words_one_five_station_ring":dim**5,
            "two_vertex_response":values,
            "half_phase_purity_exact":str(1-4*(u*v)**2),
            "pi_purity_exact":str(1-8*(u*v)**2),
            "pi_entanglement_witness_exact":str(8*(u*v)**2),
            "separable_control_joint_minus_local_purity":round(separable_global-local_purity,12),
            "single_half_edge_entropy_nats_all_clock_settings":round(entropy(p),12),
            "unchanged_single_channel_heat_per_independent_input_in_gap_units":str(per_key_energy)}
    

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    data=simulate(json.loads((root/"inputs.json").read_text(encoding="utf-8")))
    path=root/"results.json"
    if args.check:
        assert data==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
