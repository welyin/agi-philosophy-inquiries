"""Build the four-C herald from the old birth and inspect its physical exchanges."""
import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a, b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-12)


def permute_compact(words, i, j):
    matrix=np.zeros((len(words),len(words)),dtype=int)
    for index,word in enumerate(words):
        out=word.copy()
        out[i],out[j]=out[j],out[i]
        matrix[words.index(out),index]=1
    return matrix


def born_records(config):
    old=runpy.run_path(str(HERE/config["original_birth"]))
    E,_=old["original"]()
    source=runpy.run_path(str(HERE/config["role_rule"]))
    addresses=config["ordered_C_addresses"]
    xyz=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
    close(xyz.conj().T@old["Y"]@xyz,np.diag([1,-1]))
    basis_tree=np.eye(2,dtype=complex)
    layers=1
    for _ in range(config["depth"]):
        level=np.ones((1,1))
        for _ in range(layers):
            level=np.kron(level,E)
        basis_tree=level@basis_tree
        layers*=2
    logical_signs=np.kron(xyz,xyz)
    close(logical_signs.conj().T@E@xyz, np.eye(4)[:,[1,2]])
    reference=json.loads((HERE/config["role_spectrum"]).read_bytes())
    assert reference["clock"]==[0,1,0,1] and reference["charge"]==[0,0,1,1]
    for flag in (0,1):
        nodes,_=source["enumerate_tree"](3,[flag])
        assert set(address for address,role in nodes.items() if role==3)==set(addresses)
        assert nodes["LRR"]==nodes["RRR"]==flag+1 and nodes["LLR"]==nodes["RLR"]==0
    addrs=list(sorted(nodes))
    chosen=[addrs.index(addr) for addr in addresses]
    rest=[j for j in range(layers) if j not in chosen]
    sign_basis=np.ones((1,1))
    for _ in range(layers):
        sign_basis=np.kron(sign_basis,xyz)
    signed=sign_basis.conj().T@basis_tree@xyz
    columns=[]
    for s in range(2):
        signs=[(s+addr.count("R"))%2 for addr in addrs]
        expected=np.zeros(2**layers)
        expected[np.ravel_multi_index(tuple(signs),(2,)*layers)]=1
        close(signed[:,s],expected)
        columns.append(expected.reshape((2,)*layers).transpose(chosen+rest).reshape(16,16))
    return columns, E, xyz


def calculate(config):
    columns, E, xyz=born_records(config)
    words=[list(v) for v in product((0,1),repeat=4) if sum(v)==2]
    idx=[np.ravel_multi_index(tuple(w),(2,)*4) for w in words]
    cols=np.column_stack([state[idx].reshape(6*16) for state in columns])
    close(cols.T@cols,np.eye(2))
    start=[[0,0,1,1],[0,1,0,1],[0,1,1,0]]
    W=np.zeros((6,3),dtype=int)
    for i,word in enumerate(start):
        W[words.index(word),i]=1
        W[words.index([1-x for x in word]),i]=-1
    V=W/np.sqrt(2)
    exchange={(i,j):permute_compact(words,i,j) for i,j in combinations(range(4),2)}
    # This double swap maps both original words to the complementary word.
    D=exchange[(0,2)]@exchange[(1,3)]
    odd=(np.eye(6)-D)/2
    odd_tree=np.kron(odd,np.eye(16))@cols
    close(odd_tree.T@odd_tree,np.eye(2)/2)
    close(odd_tree, np.kron(V@V.T,np.eye(16))@cols)
    for j in (0,1):
        block=odd_tree[:,j].reshape(6,16)
        rest=columns[j].sum(axis=0)
        close(block,(-1)**j*np.outer(V[:,0],rest)/np.sqrt(2))
        # Born order of the spectator columns is LLR, LRR, RLR, RRR.
        # Inverse the two A (or two B), inverse the two empty-role
        # spectators in the neutral mode, then inverse their two parents.
        ordered=(np.sqrt(2)*V[:,0]@block).reshape((2,)*4).transpose(1,3,0,2).flatten()
        to_lab=np.kron(np.kron(xyz,xyz),np.kron(xyz,xyz))
        tree4=np.kron(E,E)@E
        lab=to_lab@ordered
        close(tree4@tree4.conj().T@lab,lab)
        close((xyz@np.diag([1,-1])@xyz.conj().T)@tree4.conj().T@lab,xyz[:,j])
    full_label=[tuple(e.flatten()) for e in exchange.values()]
    group={tuple(np.eye(6,dtype=int).flatten())}
    for _ in range(6):
        group|={tuple((np.array(g).reshape(6,6)@np.array(h).reshape(6,6)).flatten())
                for g in group for h in full_label}
    assert len(group)==24
    logical={p:(W.T@S@W)//2 for p,S in exchange.items()}
    for key,S in exchange.items():
        close(S@V,V@logical[key])
        close(S@(V@V.T),(V@V.T)@S)
    symmetric=list(logical.values())
    skew=[a@b-b@a for a,b in combinations(symmetric,2)]
    def rank(matrices):
        return int(np.linalg.matrix_rank(np.array(matrices).reshape(len(matrices),-1)))
    assert rank(symmetric)==6 and rank(skew)==3
    close(sum(symmetric),2*np.eye(3))
    edges=[tuple(j-1 for j in pair) for pair in config["same_role_edges"]]
    reached={tuple(np.eye(3,dtype=int).flatten())}
    for _ in range(6):
        reached|={tuple((np.array(g).reshape(3,3)@logical[edge]).flatten())
                  for g in reached for edge in edges}
    assert len(reached)==24
    for a in symmetric:
        assert any(np.array_equal(a,np.array(h).reshape(3,3)@logical[edges[0]]@np.array(h).reshape(3,3).T) for h in reached)
    def half(edge):
        return (np.eye(3)-1j*logical[edge])/np.sqrt(2)
    P,Q=half((0,1)),half((1,2))
    data={}
    for label,sequence in (("P_then_Q",Q@P),("Q_then_P",P@Q),("Q_then_Q",Q@Q)):
        prob=abs(sequence[:,0])**2
        data[label]=np.round(prob,8).tolist()
    close(data["P_then_Q"],[.5,.5,0])
    close(data["Q_then_P"],[.5,.25,.25])
    close(data["Q_then_Q"],[0,1,0])
    drift=config["half_exchange_angle_error_rad"]
    read=config["conditional_class_readout_error"]
    return {"actual_C_ports":config["ordered_C_addresses"],"all_other_named_leaves_kept":4,
       "new_born_blanks_for_full_depth_three":7,"spectrum_zero_signed_energy_and_charge_C_sector_dimension":6,
       "original_C_patterns_root_plus_minus":[start[0],[1-x for x in start[0]]],
       "qutrit_code_dimension":3,"success_probability_per_accepted_root":0.5,
       "signed_exchange_group_order":len(reached),"rank_of_real_symmetric_and_skew_parts":[rank(symmetric),rank(skew)],
       "reachable_lie_algebra_dimension":9,"traceless_dimension":8,
       "class_probabilities_given_success":data,"independent_incoherent_Q_twice_class_2":0.5,
       "per_accepted_root_joint_herald_and_class_2_coherent_or_incoherent":[0.5,0.25],
       "conditional_class_2_finite_window":{"coherent_at_least":round(float(np.cos(2*drift)**2-read),9),
            "incoherent_at_most":round(float((1+np.sin(2*drift)**2)/2+read),9)},
       "old_root_recovery":{"spectator_order":["LRR","RRR","LLR","RLR"],
           "old_inverse_births":3,"root_phase_correction":"Y",
           "requires_reversible_empty_role_work_mode":True,
           "returned_active_roles":"O root and four C as a neutral register, plus three released blanks"}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    payload=json.dumps(result,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8")!=payload:
            raise SystemExit("2009 result changed")
    else:
        path.write_text(payload,encoding="utf-8")
    print("2009",hashlib.sha256(payload.encode()).hexdigest()[:12])
