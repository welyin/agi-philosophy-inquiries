"""Heat receipts, each bipartition, and genuine entanglement in the same four qutrits."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scattering_reference import finite_controller

HERE=Path(__file__).resolve().parent
cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
words=list(itertools.product(range(3),repeat=4))
i,f=tuple(cfg["initial"]),tuple(cfg["flipped"])
li,lf=words.index(i),words.index(f)
dims=(3,)*8
cuts=[(0,)]+[(j,) for j in (1,2,3)]+[(0,j) for j in (1,2,3)]


def rounded(x):
    return float(f"{float(x):.9g}")


def partial_transpose(matrix, cut):
    axes=list(range(8))
    for s in cut:
        axes[s],axes[s+4]=axes[s+4],axes[s]
    return matrix.reshape(dims).transpose(axes).reshape(matrix.shape)


def simulate(denoms):
    little=[]
    for n in denoms:
        w=F(1,n)
        norm=1+w+w*w
        little.append([v/norm for v in (1,w,w*w)])
    initial=[math.prod(little[j][v] for j,v in enumerate(word)) for word in words]
    pi,pf=initial[li],initial[lf]
    transfer=(pi-pf)/2
    ratio=pi/pf
    affinity=math.log(float(ratio))
    rho0=np.diag([float(v) for v in initial])
    unitary=np.eye(81,dtype=complex)
    for row in (li,lf):
        for col in (li,lf):
            unitary[row,col]=(1 if row==col else -1j)/math.sqrt(2)
    rho=unitary@rho0@unitary.conj().T
    assert np.allclose(rho.diagonal().real[[li,lf]],float((pi+pf)/2))
    off=abs(rho[li,lf])
    assert abs(off-abs(float(transfer)))<1e-15
    middle_terms=[]
    npt_count=0
    for cut in cuts:
        g=tuple(i[j] if j in cut else f[j] for j in range(4))
        h=tuple(f[j] if j in cut else i[j] for j in range(4))
        pg,ph=initial[words.index(g)],initial[words.index(h)]
        assert pg*ph==pi*pf
        middle_terms.append(math.sqrt(float(pg*ph)))
        eig=np.linalg.eigvalsh(partial_transpose(rho,cut))[0]
        npt_count+=int(eig < -1e-13)
        assert (eig < -1e-13) == (transfer**2>pi*pf)
    gme=transfer**2>49*pi*pf
    assert (off>sum(middle_terms))==gme
    # Relative entropy: total unitary entropy is unchanged. All four marginals are diagonal.
    delta=np.array(f)-np.array(i)
    marg=[]
    for j in range(4):
        marg.append([sum(rho[t,t].real for t,word in enumerate(words) if word[j]==v)
                     for v in range(3)])
    marg=np.array(marg)
    pre=np.array(little,dtype=float)
    q=(marg-pre)@np.arange(3)
    np.testing.assert_allclose(q,float(transfer)*delta,atol=1e-14)
    assert abs(q.sum()) < 1e-14 and abs(q@np.array(cfg["lengths"]))<1e-14
    mutual=float(np.sum(-marg*np.log(marg)+pre*np.log(pre)))
    local_relative=float(np.sum(marg*np.log(marg/pre)))
    cost=float(transfer)*affinity
    assert abs(mutual+local_relative-cost) < 5e-14
    assert abs(q@np.log(denoms)-cost)<5e-14
    return {"fugacities":["1/"+str(n) for n in denoms],
            "initial_active_probability":str(pi+pf),"initial_probability_ratio":str(ratio),
            "signed_mean_exchange":str(transfer),"A_dimensionless":rounded(affinity),
            "coherence_to_cross_population_scale":rounded(off/math.sqrt(float(pi*pf))),
            "npt_bipartitions":npt_count,"genuine_four_party":gme,
            "four_site_total_correlation_nats":rounded(max(0,mutual)),
            "beta_weighted_energy_change_nats":rounded(cost),
            "unconditioned_genuine_witness":rounded(off-sum(middle_terms))}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out={"cases":[simulate(d) for d in cfg["fugacity_denominators"]],
         "resource_thresholds_at_pi_over_4":{"one_cut":rounded(2*math.asinh(1)),
                                              "genuine_four_party":rounded(2*math.asinh(7))},
         "number_of_complete_occupation_words":len(words)}
    source=json.loads((HERE.parent/"2519/inputs.json").read_text(encoding="utf8"))
    det=cfg["fugacity_denominators"][-1]
    def prob_of(word):
        return math.prod((1/n)**v/(1+1/n+1/n**2) for v,n in zip(word,det))
    out["same_finite_mass_controller"]=finite_controller(max(source["resonance_n"]),prob_of(i),prob_of(f))
    raw=json.dumps(out,indent=2)+"\n"
    if parser.parse_args().check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf8"))==out
        print("2520 "+hashlib.sha256(raw.encode()).hexdigest()[:12])
    else:
        (HERE/"results.json").write_text(raw,encoding="utf8")
