"""A private memory can be covered by its own finite sequence of pilot calls."""
from fractions import Fraction as F
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def equal(a, b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)


def ratio(x):
    f = F(float(np.real(x))).limit_denominator(10**7)
    equal(float(f),x)
    return str(f)


def memory_channel(joint, d, m):
    # All flags, visible data outputs and input addresses are retained in the sum.
    blocks = [k.reshape(d,m,d,m)[i,:,j,:]/np.sqrt(d)
              for k in joint.values() for i in range(d) for j in range(d)]
    equal(sum(b.conj().T@b for b in blocks), np.eye(m))
    return lambda rho: sum(b@rho@b.conj().T for b in blocks)


def evaluate():
    old = runpy.run_path(str(HERE/CFG["previous"]))
    old["verify_cells"]()
    q, prep, _, mixed = old["sources"]()
    reference = json.loads((HERE/CFG["old_reuse_results"]).read_bytes())
    assert ratio(q**2)==reference["roots_eligible_per_two_ready"]
    d,m=CFG["dimension_of_qutrit_pair"],CFG["private_addresses"]
    equal(mixed,np.eye(d)/d)
    equal(prep,np.eye(d)*prep[0,0])
    equal(np.linalg.norm(prep)**2,q**2)
    projs=old["P"]
    shift=np.roll(np.eye(m),1,axis=0)
    addr=np.eye(3)[:,CFG["material_basis_permutation"]]
    error_op=np.kron(addr,addr)
    identity=np.eye(d)
    sigma=np.diag([1.,0.,0.])
    private_eye=np.eye(m)
    bad_address=CFG["bad_memory_address"]
    controlled=sum(np.kron(error_op if j==bad_address else identity,
                           np.diag(private_eye[j])) for j in range(m))
    mass=q**2
    out={}
    for name,control in [("ideal",np.eye(d*m)),("bad_at_2",controlled)]:
        joint={s:np.kron(p,shift if s=="minus" else private_eye)@control
               for s,p in projs.items()}
        for s,k in joint.items():
            equal(k.conj().T@k,np.kron(projs[s],private_eye))
        step=memory_channel(joint,d,m)
        states=[sigma]
        for _ in range(m-1):
            states.append(step(states[-1]))
        pooled=sum(states)/len(states)
        equal(pooled,np.diag([19,7,1])/27)
        ranks=[int(np.linalg.matrix_rank(sum(states[:i+1]))) for i in range(m)]
        assert ranks==[1,2,3]
        checks={}
        for j,rho in list(enumerate(states))+[("pooled",pooled)]:
            vals={}
            for s,k in joint.items():
                rank=round(np.trace(projs[s]).real)
                ref=projs[s].ravel()/np.sqrt(rank)
                blocks=k.reshape(d,m,d,m)
                overlap=0.
                raw=0.
                for a in range(m):
                    for b,weight in enumerate(rho.diagonal()):
                        item=blocks[:,a,:,b]
                        overlap += weight*abs(np.vdot(ref,item.ravel()))**2/rank
                        raw += weight*abs(np.vdot(prep,item@prep))**2
                equal(raw,mass**2*(rank/d)**2*overlap)
                vals[s]={"conditional_partner_projection":ratio(overlap),
                         "challenge_two_roots_correct_tag_and_returns":ratio(raw)}
            checks[str(j)]=vals
        out[name]={"history_memory_populations":[[ratio(x) for x in r.diagonal()] for r in states],
                   "support_ranks":ranks,"pooled_memory":[ratio(x) for x in pooled.diagonal()],
                   "challenge":checks}
        if name=="bad_at_2":
            assert [checks[str(i)]["minus"]["conditional_partner_projection"] for i in range(3)]==["1","1","73/81"]
            assert checks["pooled"]["plus"]["conditional_partner_projection"]=="235/243"
            # Reuse the *observed* first minus output in the next call. It stays
            # antisymmetric and gives the second minus with conditional probability one.
            k=joint["minus"]
            init=np.kron(mixed,sigma)
            once=k@init@k.conj().T
            twice=k@once@k.conj().T
            equal(np.trace(once),1/3)
            equal(np.trace(twice),1/3)
            twice_m=np.trace(twice.reshape(d,m,d,m),axis1=0,axis2=2)
            equal(twice_m,np.diag([0,0,1/3]))
            reused=sum(v@u@init@u.conj().T@v.conj().T
                       for u in joint.values() for v in joint.values())
            reused_m=np.trace(reused.reshape(d,m,d,m),axis1=0,axis2=2)
            equal(reused_m,np.diag([2/3,0,1/3]))
            out[name]["loss_on_fresh_challenge_after_unselected_two_call_refeed"]=ratio(
                reused_m[bad_address,bad_address]*8/9)
            probe=np.kron(np.eye(d)[0],np.eye(m)[bad_address])
            changed=joint["plus"]@probe
            equal(np.linalg.norm(changed),1)
            equal(np.vdot(changed,probe),0)
    # A fixed last pilot length alone need not cover earlier private states.
    last_only=[np.linalg.matrix_rank(np.linalg.matrix_power(shift,i)@sigma@
                                    np.linalg.matrix_power(shift,i).T) for i in range(m)]
    assert max(last_only)==1
    weights=[mass**i for i in CFG["range_of_prefix_lengths"]]
    biased=sum(w*r for w,r in zip(weights,states))/sum(weights)
    assert ratio(np.linalg.eigvalsh(biased)[0])=="9/4753"
    return {"models":out,"reused_first_negative_second_negative_probability":"1/3",
            "same_address_third_call_error_given_negative_pair":"1",
            "prebank_three_qualified_double_roots_per_six_ready_roots":ratio(mass**3),
            "with_two_inverse_readers_common_multiplier":str(F(3,8)**8),
            "lambda_min_if_raw_quotas_pool_only_eligible_trials":"9/4753",
            "single_fixed_last_length_rank_in_cycle_counterexample":int(last_only[-1])}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(evaluate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if data!=path.read_bytes():
            raise SystemExit("2021 source, private reachability or paid verification changed")
    else:
        path.write_bytes(data)
    print("2021",hashlib.sha256(data).hexdigest()[:12])
