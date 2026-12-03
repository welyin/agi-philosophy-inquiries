"""Same positive pair contact at two addresses of the old three-dimer code."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

HERE=Path(__file__).resolve().parent


def bound_close(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-11)


def number(x):
    out=round(float(np.real(x)),12)
    return out if out else 0.


def physical_swap(i,j):
    return np.eye(64).reshape((2,)*6+(64,)).swapaxes(i,j).reshape(64,64)


def evolution(h,t):
    vals,vecs=np.linalg.eigh(h)
    return (vecs*np.exp(-1j*t*vals))@vecs.conj().T


def alternative_probability(j,gap,t):
    detuning=2*gap-j/2
    width=np.sqrt(detuning**2+3*j*j/4)
    envelope=(3*j*j/4)/width**2
    return envelope*np.sin(t*width/2)**2,envelope


def verify_role_transfer_on_leakage(states):
    # The old 1--7 swap with last pair singlet transports even v and T through recharge.
    singlet=np.array([0.,1.,-1.,0.])/np.sqrt(2)
    daughters=np.kron(states,singlet[:,None])
    project=np.kron(np.eye(64),np.outer(singlet,singlet))
    swapped=daughters.reshape((2,)*8+(5,)).swapaxes(0,6).reshape(256,5)
    bound_close(project@swapped,daughters/2)
    parents=(2/np.sqrt(3))*(swapped-project@swapped)
    bound_close(parents.conj().T@parents,np.eye(5))
    parents_swapped=parents.reshape((2,)*8+(5,)).swapaxes(0,6).reshape(256,5)
    bound_close((2/np.sqrt(3))*project@parents_swapped,daughters)


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    spec=importlib.util.spec_from_file_location("old2331",HERE/cfg["physical_spin_basis"])
    basis_module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(basis_module)
    states=basis_module.physical_basis()
    verify_role_transfer_on_leakage(states)
    logical=states[:,1:4]
    eye=np.eye(64)
    gap=cfg["dimer_triplet_cost_over_J"]
    active=cfg["contact_J_over_J"]
    t=2*np.pi
    hd=gap*sum((eye+physical_swap(*p))/2 for p in cfg["dimer_pairs"])
    bound_close(states.conj().T@hd@states,np.diag(np.array([0,2,2,2,3])*gap))
    contacts=[j*(physical_swap(*p)/2-eye/4) for j,p in zip(active,cfg["zero_based_leaf_contacts"])]
    full_steps=[]
    ideal_steps=[]
    small_steps=[]
    for pair,(j,v) in enumerate(zip(active,contacts)):
        u=evolution(hd+v,t)
        sv=states.conj().T@v@states
        bound_close(v@states,states@sv)
        sm=evolution(states.conj().T@(hd+v)@states,t)
        bound_close(u@states,states@sm)
        step=logical.conj().T@v@logical
        predicted=np.zeros((3,3))
        predicted[pair,pair+1]=predicted[pair+1,pair]=j/4
        predicted[2 if pair==0 else 0,2 if pair==0 else 0]=-j/2
        bound_close(step,predicted)
        ideal_steps.append(evolution(step+2*gap*np.eye(3),t))
        full_steps.append(u)
        small_steps.append(sm)
    orders={}
    for first,last,name in ((0,1,"AB_then_BC"),(1,0,"BC_then_AB")):
        u=full_steps[last]@full_steps[first]
        target=ideal_steps[last]@ideal_steps[first]
        cols=u@logical
        block=logical.conj().T@cols
        counts=abs(states.conj().T@cols[:,0])**2
        bound_close(counts.sum(),1.)
        mean_return=np.vdot(block,block).real/3
        bell=abs(np.vdot(target,block)/3)**2
        worst=np.linalg.eigvalsh(np.eye(3)-block.conj().T@block)[-1]
        # Fully accounting for conditional switching work; the incoming material is EA.
        a=logical[:,0]
        mid=full_steps[first]@a
        end=cols[:,0]
        mean=lambda psi,op:np.vdot(psi,op@psi).real
        work=[mean(a,contacts[first]),mean(mid,contacts[last]-contacts[first]),-mean(end,contacts[last])]
        stored=mean(end,hd)-mean(a,hd)
        bound_close(sum(work),stored)
        dephased=sum(abs(np.vdot(target[:,k],block[:,k]))**2 for k in range(3))/9
        orders[name]={"EA_to_EC_probability":number(counts[3]),
                      "all_EA_endpoints_v_EA_EB_EC_T":list(map(number,counts)),
                      "ideal_EA_to_EC":number(abs(target[2,0])**2),
                      "full_partner_and_target_Bell_overlap":number(bell),
                      "mean_code_return":number(mean_return),
                      "Bell_conditional_on_code_return":number(bell/mean_return),
                      "largest_leakage_over_unknown_inputs":number(worst),
                      "same_populations_input_address_record_Bell_overlap":number(dephased),
                      "EA_switching_work_on_rewire_off_in_J":list(map(number,work)),
                      "EA_final_bare_energy_change_over_J":number(stored)}
    reverse=small_steps[0][3,0]*small_steps[1][0,1]
    bound_close(reverse,(small_steps[0]@small_steps[1])[3,1])
    p1,b1=alternative_probability(active[0],gap,t)
    p2,b2=alternative_probability(active[1],gap,t)
    bound_close(abs(reverse)**2,p1*p2)
    assert orders["AB_then_BC"]["EA_to_EC_probability"]>.99
    assert orders["BC_then_AB"]["EA_to_EC_probability"]<1e-6
    return {"round":2331,"Jt_over_hbar_per_pulse":number(t),"gap_d_over_J":gap,
            "pulse_duration_ms_if_separately_calibrated":number(1000/cfg["illustrative_J_over_planck_hz"]),
            "reverse_two_pulse_uniform_probability_ceiling":number(b1*b2),
            "orders":orders,"parent_64_dimensions_verified":True,"physical_data_taken":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    encoded=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode("utf-8")
    dest=HERE/"results.json"
    if parser.parse_args().check:
        if encoded!=dest.read_bytes():
            raise SystemExit("2331 data mismatch")
    else:
        with dest.open("xb") as stream:
            stream.write(encoded)
    print("2331",hashlib.sha256(encoded).hexdigest()[:12])
