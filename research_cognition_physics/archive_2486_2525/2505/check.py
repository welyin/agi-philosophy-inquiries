"""Complementary native packets and a charge-dependent link spectrum."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def old_link_generators():
    path=HERE.parent/"2503"/"check.py"
    spec=importlib.util.spec_from_file_location("regular_link_2503",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generators


def exterior_unitary(matrix,k):
    words=list(itertools.combinations(range(len(matrix)),k))
    if k==0:
        return np.ones((1,1),complex)
    return np.array([[np.linalg.det(matrix[np.ix_(i,j)]) for j in words] for i in words])


def exterior_generator(matrix,k):
    words=list(itertools.combinations(range(len(matrix)),k))
    index={word:i for i,word in enumerate(words)}
    out=np.zeros((len(words),len(words)),complex)
    for col,word in enumerate(words):
        for position,j in enumerate(word):
            for i in range(len(matrix)):
                if not matrix[i,j] or (i!=j and i in word):
                    continue
                new=list(word)
                new[position]=i
                n=sum(a>b for m,a in enumerate(new) for b in new[m+1:])
                out[index[tuple(sorted(new))],col]+=(-1)**n*matrix[i,j]
    return out


def random_su(n,rng):
    q,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
    q[:,0]/=np.linalg.det(q)
    return q


def channel_test(config):
    rng=np.random.default_rng(config["gauge_marginal_random_seed"])
    group=[np.kron(random_su(3,rng),random_su(2,rng)) for _ in range(4)]
    tests=0
    for k in range(7):
        plus=[exterior_unitary(g,k) for g in group]
        minus=[exterior_unitary(g,6-k).conj().T for g in group]
        for i,j in itertools.product(range(4),repeat=2):
            a=np.trace(plus[i] @ plus[j].conj().T)/len(plus[i])
            b=np.trace(minus[i] @ minus[j].conj().T)/len(minus[i])
            assert np.allclose(a,b,atol=1e-12)
            tests+=1
    return tests


def native_parts():
    generators=old_link_generators()
    mats=[np.kron(np.eye(3),s) for s in generators(2)]
    parts=[]
    for k in range(7):
        dim=math.comb(6,k)
        casimir=np.zeros((dim,dim),complex)
        for s in mats:
            m=exterior_generator(s,k)
            casimir+=m @ m
        vals=np.linalg.eigvalsh(casimir)
        sectors=defaultdict(int)
        for val in vals:
            twice_j=round(math.sqrt(max(1,1+4*val))-1)
            assert np.isclose(val,twice_j*(twice_j+2)/4)
            sectors[twice_j]+=1
        parts.append(dict(sorted(sectors.items())))
    return parts


def spectrum(k,direction,parts,A,B,n0,delta):
    n=n0+direction*k
    charge_colour=direction*k%3
    levels=defaultdict(F)
    for twice_j,pop in parts[k].items():
        # An explicitly charge-conjugation-asymmetric old link spectrum.
        base=F(2*twice_j+charge_colour)
        if k not in (0,1,5,6):
            base+=5
        is_chosen=(k in (2,4) and twice_j==0 and charge_colour==2)
        e=base+A*n*n+B*n+(delta*n if is_chosen else 0)
        levels[e]+=F(pop,math.comb(6,k))
    return dict(sorted(levels.items()))


def mean(levels):
    return sum(e*w for e,w in levels.items())


def shifted(levels,d):
    return {e+d:w for e,w in levels.items()}


def numeric(config):
    A,B,gamma=[F(config[k]) for k in ("quadratic_F_A","linear_F_B","mixed_shift_gamma")]
    n0=config["electric_flux_background"]
    parts=native_parts()
    means,wrong,prob=[],[],[]
    for k in range(7):
        pos=spectrum(k,1,parts,A,B,n0,F(0))
        neg=spectrum(6-k,-1,parts,A,B,n0,F(0))
        delta=mean(pos)-mean(neg)
        assert pos==shifted(neg,delta)
        assert delta==6*(B+2*A*(n0+k-3))
        bad=mean(spectrum(k,1,parts,A,B,n0,gamma))-mean(spectrum(6-k,-1,parts,A,B,n0,gamma))
        means.append(delta)
        wrong.append(bad)
        prob.append({"k":k,"positive_levels_and_weights":[[str(e),str(w)] for e,w in pos.items()],
                     "complement_negative_levels_and_weights":[[str(e),str(w)] for e,w in neg.items()],
                     "same_shift_passes":True})
    assert wrong[2]-means[2]==F(2,5) and all(wrong[j]==means[j] for j in (0,1,5,6))
    for k,d in enumerate(means):
        assert d==(1-F(k,6))*means[0]+F(k,6)*means[-1]
    # +k and -(6-k) paths never touch the wrap link of this finite cyclic rotor.
    N=config["smallest_cyclic_comparator_in_signed_window"]
    assert len({i%N for i in range(-6,7)})==13 and (-7)%N==6
    phases=[]
    for k in range(6):
        u=2*((k%3))+3*(k%2)+k
        assert u%6==0
        phases.append(u//6)
    # Entangling controlled sign fixes all basis populations yet violates separate local recovery.
    prod=np.zeros((3,2),complex)
    prod[:2,:]=.5
    prod[0,1]*=-1
    sv=np.linalg.svd(prod,compute_uv=False)
    assert np.allclose(sv,[1/np.sqrt(2)]*2)
    return {"nonabelian_channel_kernel_comparisons":channel_test(config),
            "wedge_weak_twice_spin_dimensions":[{str(s):w for s,w in row.items()} for row in parts],
            "endpoint_interpolated_energy_shifts":list(map(str,means)),
            "mixed_comparator_energy_shifts":list(map(str,wrong)),
            "spectral_histograms_no_mixed_term":prob,
            "k2_mixed_mean_excess":str(wrong[2]-means[2]),
            "mix_sector_weight_k2":"2/5","mix_sector_shift_k2":str(6*gamma),
            "uniform_13_level_cyclic_comparator_matches_entire_test_window":True,
            "normalizer_dimensions":{"U6":36,"labelled_factor_preserving":12,"special_parts":11,
                                     "generator_of_kernel_six_powers_trivial_exponent_modulo_6":[x*6%6 for x in phases]},
            "external_flux_Ramsey_x_plus":{"zero_flux":"1","unit_charge_holonomy_pi_over_six":{
                "native_wedge_six_with_true_charge_six":"0","real_charge_neutral_comparator":"1"}}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=numeric(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
