"""Two independent resonant rotors in cascade; no cutoffs in the reached rotor modes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def traceless_basis():
    basis=[]
    units=np.eye(9).reshape(3,3,3,3)
    for i in range(3):
        for j in range(i+1,3):
            basis += [(units[i,j]+units[j,i])/math.sqrt(2),
                      1j*(units[j,i]-units[i,j])/math.sqrt(2)]
    basis += [np.diag([1,-1,0])/math.sqrt(2),np.diag([1,1,-2])/math.sqrt(6)]
    return np.array(basis)


def selected_pair(t,initial,old_bell=False):
    # The two adjoint indices factor. Retain the positive leg's index after the local decoders.
    positive_kraus=math.sqrt(3/8)*t
    # After the local readout isometries, the amplitudes with left row i and right column i.
    pieces=[]
    for i in range(3):
        rest=[x for x in range(3) if x!=i]
        mats=[]
        for s in rest:
            for v in rest:
                left=np.einsum("a,ajk->jk",t[:,i,s],positive_kraus)
                right=np.einsum("a,ajk->jk",t[:,v,i],positive_kraus)
                mat=right@left
                expect=np.zeros((3,3))
                expect[i,i]=(3/8)*(s==v)
                np.testing.assert_allclose(mat,expect,atol=1e-13)
                mats.append(mat)
        if old_bell:
            # The old Bell projection on both legs gave two independent rank-eight Bell states.
            amplitude=np.array([sum(t[a,i,s]*t[a,v,i] for a in range(8))/math.sqrt(8)
                                for s in rest for v in rest])
            rho=np.outer(amplitude,amplitude.conj())
        else:
            rho=np.array([[np.trace(a@initial@b.conj().T) for b in mats] for a in mats])
        pieces.append(rho)
    out=sum(pieces)
    probability=np.trace(out).real
    out=out/probability
    x=np.array([[0,1],[1,0]])
    z=np.diag([1,-1])
    return probability, np.trace(out@np.kron(x,x)).real, np.trace(out@np.kron(z,z)).real


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    assert cfg["qutrit_dimension"]==3
    prev=json.loads((HERE.parent/"2075/independent_results.json").read_bytes())
    assert abs(prev["quench_g_over_B"]-27/7)<1e-9
    t=traceless_basis()
    o=np.array([np.kron(a,b.conj()) for a in t for b in t])
    blocks=3*o/8
    np.testing.assert_allclose(sum(k.conj().T@k for k in blocks),np.eye(9),atol=1e-13)
    # Resolve the original partner; no result is inferred from an angular sampling quadrature.
    bell_amplitudes=np.einsum("aij,bji->ab",blocks,blocks)/9
    np.testing.assert_allclose(bell_amplitudes,np.eye(64)/64,atol=1e-13)
    old_pass=np.sum(abs(bell_amplitudes)**2)
    normalized=bell_amplitudes/math.sqrt(old_pass)
    marginal=normalized@normalized.conj().T
    np.testing.assert_allclose(marginal,np.eye(64)/64,atol=1e-13)
    # Actual local inverse contact and projection onto the constant rotor, with local Phi_9.
    decoded=blocks.conj().transpose(0,2,1).reshape(64,81)/3
    np.testing.assert_allclose(decoded@decoded.conj().T,np.eye(64)/64,atol=1e-13)
    read=1/64
    # Check both genuine carrier position transfers including a nontrivial change of frame.
    phase=np.exp(2j*np.pi*np.arange(3)/3)
    w=np.kron(np.diag(phase),np.roll(np.eye(3),1,axis=0))
    zeros=np.zeros((9,9))
    hop=np.block([[zeros,w.conj().T],[w,zeros]])
    np.testing.assert_allclose(hop@hop,np.eye(18),atol=1e-13)
    np.testing.assert_allclose(w.conj().T@w,np.eye(9),atol=1e-13)
    transported=np.einsum("aij,bji->ab",w.conj().T@blocks@w,blocks)/9
    np.testing.assert_allclose(transported@transported.conj().T,np.eye(64)/64**2,atol=1e-13)
    sample=np.array([1,2j,-3])/math.sqrt(14)
    ready,xx,zz=selected_pair(t,np.eye(3)/3)
    np.testing.assert_allclose(selected_pair(t,np.outer(sample,sample.conj())),
                               [ready,xx,zz],atol=1e-13)
    after,_,_=selected_pair(t,np.eye(3)/3,old_bell=True)
    np.testing.assert_allclose([old_pass,ready,after,xx,zz],[1/64,9/32,3/4,1,1],atol=1e-13)
    # Dephase the left retained register in its diagonal/off-diagonal coordinate basis.
    bell=np.array([1,0,0,1])/math.sqrt(2)
    classical=np.diag(bell**2)
    xx_matrix=np.kron([[0,1],[1,0]],[[0,1],[1,0]])
    zz_matrix=np.kron(np.diag([1,-1]),np.diag([1,-1]))
    assert abs(np.trace(classical@xx_matrix))==0 and abs(np.trace(classical@zz_matrix)-1)<1e-13
    accepted=read**2*ready
    return {"old_partner_bell_success":old_pass, "old_partner_pass_rotor_schmidt_rank":64,
            "each_rotor_kinetic_energy_over_B_after_write":3,
            "local_readout_ground_probability":read,"both_readouts_ground":read**2,
            "classical_address_filter_given_two_ground_without_old_partner_read":ready,
            "classical_address_filter_given_two_ground_and_old_bell":after,
            "useful_spatial_qubit_pair_per_fully_ready_trial_with_no_old_read":accepted,
            "old_bell_and_local_qubit_pair_per_ready_trial":old_pass*read**2*after,
            "old_bell_given_successful_local_pair":old_pass*after/ready,
            "root_material_ready_if_six_independent_single_attempts":cfg["source_one_shot"]**6,
            "qubit_witness_per_raw_six_tree_attempt":cfg["source_one_shot"]**6*accepted,
            "local_readers_conditional_xx":xx,"local_readers_conditional_zz":zz,
            "kinetically_unchanged_dephased_left_witness_xx":0,
            "kinetically_unchanged_dephased_left_witness_zz":1}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result={key:float(f"{v:.12g}") for key,v in calculate().items()}
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_bytes())
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
