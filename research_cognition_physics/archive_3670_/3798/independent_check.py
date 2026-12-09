"""Full fermionic two-electron circuit with finite splitter imbalance and a hidden mode."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))

pairs=list(itertools.combinations(range(8),2))
ipair={p:i for i,p in enumerate(pairs)}
cross=[ipair[(a,4+b)] for a in range(4) for b in range(4)]
both=[[i for i,(a,b) in enumerate(pairs) if a//4==b//4==k] for k in range(2)]

def splitter(t):
    sp=np.array([[np.sqrt(t),1j*np.sqrt(1-t)],[1j*np.sqrt(1-t),np.sqrt(t)]])
    v=np.kron(sp,np.eye(4));a,b=np.transpose(pairs)
    s=v[a[:,None],a]*v[b[:,None],b]-v[a[:,None],b]*v[b[:,None],a]
    assert np.linalg.norm(s.conj().T@s-np.eye(len(s)))<1e-12
    return s

def projected(rho,indices):
    out=np.zeros_like(rho);out[np.ix_(indices,indices)]=rho[np.ix_(indices,indices)]
    return out

def propagate(left,right,t1,t2):
    rho=np.zeros((len(pairs),len(pairs)),complex);rho[np.ix_(cross,cross)]=np.kron(left,right)
    first,second=splitter(t1),splitter(t2)
    out=first@rho@first.conj().T
    intermediate=sum(projected(out,k) for k in both)
    p1=intermediate.trace().real
    whole=(second@intermediate@second.conj().T)[np.ix_(cross,cross)]
    p=whole.trace().real; whole/=p
    state=whole.reshape([2]*8)
    # (label_A, hidden_A, label_B, hidden_B) on each side of the density matrix
    target=np.einsum("aibjcidj->abcd",state).reshape(4,4)
    total_swap=np.eye(16).reshape(4,4,4,4).transpose(0,1,3,2).reshape(16,16)
    singlet=np.array([0,1,-1,0])/np.sqrt(2)
    fidelity=(singlet@target@singlet).real
    neg=np.linalg.eigvalsh(target.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4))
    return {"first_same":float(p1),"both_stages":float(p),"total_swap":float(np.trace(total_swap@whole).real),
            "target_swap":float(1-2*fidelity),"target_singlet":float(fidelity),
            "target_negativity":float(-neg[neg<0].sum()),"target_state_real":target.real.tolist()}

def run(cfg):
    pure=np.diag([1.,0.]);mix=np.eye(2)/2
    def outer(v):return np.outer(v,np.conj(v))
    out={}
    for t,u in cfg["finite_tests_T"]:
        truth={}
        for zeta in cfg["pure_wavepacket_overlap_squared"]:
            f=np.array([math.sqrt(zeta),math.sqrt(1-zeta)])
            row=propagate(np.kron(mix,pure),np.kron(mix,outer(f)),t,u)
            assert abs(row["target_swap"]-(.5-zeta)/(1-.5*zeta))<1e-12
            assert abs(row["both_stages"]-4*t*(1-t)*u*(1-u)*(1-.5*zeta))<1e-12
            truth[str(zeta)]=row
        ideal=truth["1.0"]
        # Same individual target marginal I/2, but each emission copies its bit into a hidden mode.
        tagged=np.diag([.5,0,0,.5])
        dephased=propagate(tagged,tagged,t,u)
        pure_tag=propagate(np.kron(pure,mix),np.kron(pure,mix),t,u)
        for rival in [dephased,pure_tag]:
            for key in ("first_same","both_stages","total_swap"):assert abs(rival[key]-ideal[key])<1e-12
            assert abs(rival["target_negativity"])<1e-12
        out[f"{t},{u}"]={"factorized_wavepacket_tests":truth,"hidden_copy":dephased,"pure_target_mixed_hidden":pure_tag}
    same_lo,same_hi=cfg["same_first_output_true_probability_interval"]
    tlo,thi=cfg["splitter1_T_range"];slo,shi=cfg["splitter2_T_range"]
    assert tlo<=.5<=thi and slo<=.5<=shi
    fmin=same_lo
    fmax=same_hi/min(4*tlo*(1-tlo),4*thi*(1-thi))
    qmin=same_lo*min(2*slo*(1-slo),2*shi*(1-shi))
    hidden_bad=sum(cfg["actual_source_marginal_unread_mode_failure_each_at_most"])
    F=1-hidden_bad/fmin
    eta=cfg["detected_valid_fraction_at_least"];b=cfg["false_success_per_offered_pair_at_most"]
    fend=1-(1-F+b/qmin)/eta-cfg["accepted_record_trace_distance_disturbance_at_most"]
    alpha=cfg["family_failure_for_two_marginal_mode_population_tests"]
    e0=cfg["per_marginal_assumed_true_failure"]; eps=min(cfg["actual_source_marginal_unread_mode_failure_each_at_most"])-e0
    # If the two observed failure fractions <= e0, this yields each true rate <= e0+eps.
    N=math.ceil(math.log(2/alpha)/(2*eps**2))
    ref=read(cfg["reference"]); pos=ref["column_order"].index("force_change_aN")
    force=ref["rows"][cfg["reference_row"]]["symmetric_orbital"][pos]
    singlet=np.array([0,1,-1,0])/np.sqrt(2)
    # Row labels AB and column labels their original partners a,b.
    contracted=outer(singlet)@(np.eye(4)/2)
    first_probability=np.linalg.norm(contracted)**2
    contracted/=np.sqrt(first_probability)
    external=contracted.conj().T@contracted
    pair_aa=np.einsum("abij,cbkj->aick",contracted.reshape(2,2,2,2),contracted.reshape(2,2,2,2).conj()).reshape(4,4)
    bell=np.array([1,0,0,1])/np.sqrt(2)
    return {"physical_Fock_evolution":out,"total_odd_fraction_interval":[fmin,fmax],
            "true_accept_floor_before_count_loss":qmin,"ideal_selected_target_F_lower":F,
            "detected_target_singlet_lower":fend,"target_swap_upper_after_imperfections":1-2*fend,
            "pure_and_hidden_copy_same_force_aN":force,"sufficient_mode_checks_per_arm":N,
            "two_Bell_sources_first_postselection_probability":float(first_probability),
            "conditional_external_partner_singlet":float(singlet@external@singlet),
            "conditional_original_local_reference_Bell":float(bell@pair_aa@bell)}

def equal(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=3e-10)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    opt=parser.parse_args(); result=run(read("independent_inputs.json"))
    if opt.check:
        assert equal(result,read("independent_results.json"))
        print("3798 physical Fock circuit, hidden-copy false positive and modal fidelity bound reproduced")
    else:(HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
