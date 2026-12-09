"""Three-electron Fock enumeration, calibrated two-body work and finite counting errors."""
from pathlib import Path
import argparse
import itertools
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def count(spec,W):
    """Explicit antisymmetric Slaters with three occupied input ports and unresolved output labels."""
    d=len(spec)
    full=np.kron(W,np.eye(d))
    dest=list(itertools.combinations(range(3*d),3))
    rows=np.array(dest)
    group=np.array([max(np.bincount(row//d,minlength=3)) for row in rows])
    bins=np.zeros(4)
    for labels in itertools.product(range(d),repeat=3):
        cols=np.arange(3)*d + labels
        weights=np.prod([spec[a] for a in labels])
        p=abs(np.linalg.det(full[rows[:,:,None],cols]))**2
        assert abs(p.sum()-1)<1e-12
        bins+=weights*np.bincount(group,weights=p,minlength=4)
    return bins[1:]


def tails(p,N,cut):
    terms=[math.comb(N,i)*p**i*(1-p)**(N-i) for i in range(cut)]
    below=math.fsum(terms)
    return below,1-below


def calc(c):
    mat=read(c["material"])
    assert len(c["granted_inputs"])==3 and mat["n_electrons"]==2
    w=np.exp(2j*np.pi*np.outer(np.arange(3),np.arange(3))/3)/math.sqrt(3)
    assert np.linalg.norm(w.conj().T@w-np.eye(3))<1e-12
    coeff=np.poly([0.,*c["iid_spectra"][1]])
    coeff[-1]=c["rank_four_same_first_three_e4"]
    roots=np.roots(coeff)
    assert max(abs(roots.imag))<1e-10 and min(roots.real)>0
    out={"iid":{}}
    for i,spec in enumerate([*c["iid_spectra"],sorted(roots.real,reverse=True)]):
        pair=sum(x*x for x in spec)
        cubic=sum(x**3 for x in spec)
        p111,p21,p3=count(spec,w)
        predict_111=(2+3*pair+4*cubic)/9
        predict_3=(1-3*pair+2*cubic)/9
        assert max(abs(p111-predict_111),abs(p3-predict_3))<1e-12
        EY=p21+3*p3
        var=p21+9*p3-EY**2
        out["iid"][str(i)]={"spectrum":list(spec),"two_body_swap":pair,"three_cycle":cubic,
                            "every_port_one":p111,"double_and_single":p21,
                            "all_at_one_port":p3,"pair_gate_mean_work_U":EY,
                            "pair_gate_variance_work_U2":var,
                            "triple_work_ticket_over_h_GHz":3*c["pair_contact_over_V"]*mat["interaction_over_h_GHz"]}
    null=c["source_and_loaded_dynamics_trace_distance"]+c["dark_triple_probability_upper"]
    # In the rank-three product source the three original labels differ with probability 1/9.
    all_distinct=6*np.prod(c["iid_spectra"][1])
    pmin=all_distinct*3*(1/3-c["one_body_output_probability_absolute_tolerance"])**3
    alt=(pmin-c["source_and_loaded_dynamics_trace_distance"])*c["per_particle_count_efficiency_lower"]**3
    n,cut=c["heralded_trials"],c["decide_rank_three_candidate_at_least_triples"]
    false_pos=tails(null,n,cut)[1]
    false_neg=tails(alt,n,cut)[0]
    assert max(false_pos,false_neg)<c["family_failure_limit"]
    out["finite_triple_screen"]={"ideal_alternative_lower_after_mixer_error":pmin,
            "observed_null_upper":null,"observed_alternative_lower":alt,
            "false_positive_upper":false_pos,"false_negative_upper":false_neg}
    return out


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=calc(read("independent_inputs.json"))
    if args.check:
        assert close(result,read("independent_results.json"))
        print("3797 three-fermion census, energy tickets, rank-four rival and finite count risk checked")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
