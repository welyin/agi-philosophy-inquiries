"""Use all sixteen sign words and a one-quantum neutral dual rail."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent
I2=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])
H=(X+Z)/np.sqrt(2)
I16=np.eye(16)


def swap(i,j):
    op=np.zeros((16,16))
    for n in range(16):
        word=list(f"{n:04b}")
        word[i],word[j]=word[j],word[i]
        op[int("".join(word),2),n]=1
    return op


def rotate(axis,t):
    return np.cos(t)*np.eye(len(axis))-1j*np.sin(t)*axis


def controlled(op):
    z=np.zeros_like(op)
    return np.block([[np.eye(len(op)),z],[z,op]])


def pair_unitary(order, operator):
    # |00> and |11> are not affected by this chosen extension.
    sites=[int(word,2) for word in order]
    matrix=np.eye(4,dtype=complex)
    matrix[np.ix_(sites,sites)]=operator
    return matrix


def transfer(cfg):
    p,r=swap(0,1),swap(1,2)
    energy=sum((I16-swap(i,j))/2 for i,j in itertools.combinations(range(4),2))
    energy_val,vectors=np.linalg.eigh(energy)
    q=vectors[:,np.isclose(energy_val,3)]
    x=(2*r+p)/np.sqrt(3)
    y=1j*(p@r-r@p)/np.sqrt(3)
    yval,ybasis=np.linalg.eigh(q.T.conj()@y@q)
    s0=q@ybasis[:,np.argmax(yval)]
    sbasis=np.column_stack([s0,p@s0])
    assert np.allclose(y@sbasis,sbasis@Z)
    pair_singlet=np.array([0,1,-1,0])/np.sqrt(2)
    e=np.kron(pair_singlet,pair_singlet)
    f=np.zeros(16)
    for word in ("0011","1100"):
        f[int(word,2)]=1/np.sqrt(3)
    for word in ("0101","0110","1001","1010"):
        f[int(word,2)]=-1/np.sqrt(12)
    assert np.allclose(energy@np.array([e,f]).T,3*np.array([e,f]).T)
    selected=[i for i in range(16) if f"{i:04b}"[:2].count("1")==1 and f"{i:04b}"[2:].count("1")==1]
    raw=np.array([e,f]).T[selected,:]
    assert np.allclose(raw.T@raw,np.diag([1,1/3]))
    # Use the calibrated physical exchange dressing, including its action outside j=0.
    alpha,beta=json.loads((HOME/cfg["compiled_bonds"]).read_bytes())["calibrated_bond_pulse_angles"]
    v=rotate(r,beta)@rotate(p,alpha)
    dressed=v@r@v.conj().T
    reverse_control=(np.kron(H,I16)@np.kron(np.diag([1,-1j]),I16)
                     @controlled(dressed)@controlled(p)@np.kron(H,I16))
    swap_ds=controlled(p)@reverse_control@controlled(p)
    input_block=np.vstack([sbasis,np.zeros_like(sbasis)])
    changed=swap_ds@input_block
    assert np.allclose(changed,np.kron(I2,s0[:,None]),atol=2e-10)
    orient=v@rotate(r,np.pi/4)@v.conj().T
    assert np.isclose(abs(np.vdot(e,orient@s0)),1)
    low=["10","01"]
    high=["01","10"]
    prepare_pair=np.kron(pair_unitary(low,X@H),pair_unitary(high,X@H))
    initial_rails=np.kron(I2,prepare_pair@orient)@changed
    low_flip=p
    high_flip=swap(2,3)
    low_z=np.diag([1 if f"{i:04b}"[0]=="1" else -1 for i in range(16)])
    load_low_reverse=np.kron(H,I16)@controlled(low_z)@np.kron(H,I16)
    swap_dl=controlled(low_flip)@load_low_reverse@controlled(low_flip)
    final=swap_dl@controlled(high_flip)@initial_rails
    wanted=np.zeros((32,2),dtype=complex)
    matched=[int(low[j]+high[j],2) for j in (0,1)]
    for j,word in enumerate(matched):
        wanted[word,j]=1
    phase=np.vdot(wanted,final)/2
    assert np.allclose(final,phase*wanted,atol=3e-10) and np.isclose(abs(phase),1)
    # The controlled phase gate on L itself can use a dressed controlled exchange.
    hl=pair_unitary(low,H)
    local_hadamard=np.kron(hl,np.eye(4))
    assert np.allclose((local_hadamard@p@local_hadamard.conj().T)[np.ix_(selected,selected)],
                       low_z[np.ix_(selected,selected)])
    legacy=[]
    for sign in (1,-1):
        spin=rotate(r,sign*np.pi/4)@e
        coeff=sbasis.conj().T@spin
        prob0=abs(coeff[0])**2
        phase_angle=np.angle(coeff[1]*coeff[0].conjugate())
        matched_state=np.array([1,np.exp(-2j*np.pi/3)])/np.sqrt(2)
        hit=abs(np.vdot(matched_state,coeff))**2
        assert np.isclose(prob0,(2-sign*np.sqrt(3))/4)
        assert np.isclose(phase_angle,-2*np.pi/3) and np.isclose(hit,3/4)
        legacy.append({"original_sign":sign,"low_plus_at_first":round(float(prob0),11),
                       "probability_after_matching_high_result":round(float(hit),11)})
    return raw,matched,legacy


def ensembles(weight):
    sqrt=np.sqrt([weight,1-weight])
    density=np.diag(sqrt**2)
    # Store phases with sign according to |h_t>= (|0>+(-1)^t exp(i phi)|1>)/sqrt(2).
    result=[]
    for phi in (0,np.pi/2):
        sub=[]
        for t in (0,1):
            phase=(-1)**t*np.exp(-1j*phi)
            k=np.diag([1,phase])/np.sqrt(2)
            assert np.allclose(k.conj().T@k,I2/2)
            ket=np.sqrt(2)*k@sqrt
            sub.append(np.outer(ket,ket.conj()))
            test=np.array([1,phase])/np.sqrt(2)
            hit=abs(np.vdot(test,ket))**2
            assert np.isclose(hit,.5+np.sqrt(weight*(1-weight)))
        assert np.allclose(sum(sub)/2,density)
        overlap=np.sqrt(np.trace(sub[0]@sub[1]).real)
        result.append({"phase_radians":round(phi,10),"individual_probability":0.5,
                       "overlap_magnitude":round(overlap,10),"matched_low_projection":round(hit,11)})
    return result


def compute():
    cfg=json.loads((HOME/"inputs.json").read_bytes())
    assert json.loads((HOME/cfg["donor_tree"]).read_bytes())["joint_input_success"]=="1/3"
    assert json.loads((HOME/cfg["other_supply"]).read_bytes())["linear_rail_steering"]["complete_source_filter_and_restored_frame_for_d5"]=="3/1024"
    raw,matched,legacy=transfer(cfg)
    values=ensembles(cfg["ensemble_weight"])
    return {"round":2439,"new_activated_C":0,"net_charges_each_station_in_q_units":[0,0],
            "output_sign_words":[f"{i:04b}" for i in matched],
            "raw_one_each_singular_values":np.round(np.linalg.svd(raw,compute_uv=False),10).tolist(),
            "coherent_transfer_given_original_admission":"1","per_addressed_tree":"1/3",
            "registered_ensemble_rows":values,"original_signed_inputs":legacy,
            "maximum_active_neutral_quanta_for_split_record":2,
            "shared_record_and_same_low_projection_given_addressed_tree":round(values[0]["matched_low_projection"]/6,11)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(compute(),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    target=HOME/"results.json"
    if args.check or target.exists():
        assert target.read_bytes()==data
    else:
        with target.open("xb") as stream:
            stream.write(data)
    print("2439 primary",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
