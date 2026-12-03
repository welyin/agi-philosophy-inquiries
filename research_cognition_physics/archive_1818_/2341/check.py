"""Source recoupling in 15 x bar3, original partners, and the work reservoir."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rounded(x):
    a = np.asarray(x,dtype=float).round(10)
    return np.where(a == 0, 0., a).tolist()


def verify(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)


def generators():
    basis=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        d = np.zeros((3,3),complex)
        d[i,j]=1
        basis.extend([(d+d.T)/2, (d-d.T)/(2j)])
    return basis+[np.diag([1,-1,0])/2, np.diag([1,1,-2])/(2*np.sqrt(3))]


def combine(a,b):
    left=np.eye(len(a[0]))
    right=np.eye(len(b[0]))
    return [np.kron(x,right)+np.kron(left,y) for x,y in zip(a,b)]


def casimir(gens):
    return sum(g@g for g in gens)


def extremal(weights, energy, target):
    def prob(z):
        raw = weights/(z-energy)**2
        return raw/raw.sum()
    lo,hi=max(energy), max(energy)+1
    while prob(hi)@energy>target:
        hi=lo+2*(hi-lo)
    for _ in range(95):
        mid=(hi+lo)/2
        if prob(mid)@energy>target:
            lo=mid
        else:
            hi=mid
    z=(lo+hi)/2
    p=prob(z)
    dual=(z-target)*np.sum(weights/(z-energy))
    verify(p@energy,target)
    verify(dual, np.sqrt(p*weights).sum()**2)
    return z,p,dual


def calculate():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    old=json.loads((HERE/cfg['old_mean_and_sectors']).read_bytes())
    weights=np.array([float(Fraction(row['weight'])) for row in old['outcomes']])
    energy=np.array([float(Fraction(row['quadratic_energy'])) for row in old['outcomes']])
    target=float(Fraction(old['mean_after_hidden_central_shift']))
    known=float(Fraction(old['mean_after_fusion']))
    verify(weights@energy,known)
    z,p,fresh=extremal(weights,energy,target)
    f=generators()
    anti=[-g.conj() for g in f]
    old_gens=combine(combine(f,f),anti)
    val,vec=np.linalg.eigh(casimir(old_gens))
    v=vec[:,abs(val-16/3)<1e-8]
    assert v.shape==(27,15)
    reduced=[v.conj().T@g@v for g in old_gens]
    all_gens=combine(reduced,anti)
    val,vec=np.linalg.eigh(.75*casimir(all_gens))
    projectors=[]
    for record,e in zip(old['outcomes'],energy):
        u=vec[:,abs(val-e)<1e-8]
        assert u.shape[1]==record['dimension']
        projectors.append(u@u.conj().T)
    verify(sum(projectors),np.eye(45))
    root=np.eye(45)/np.sqrt(45)
    state=sum(np.sqrt(nom/den)*proj for nom,den,proj in zip(p,weights,projectors))@root
    verify(np.linalg.norm(state,'fro'),1)
    tensor=state.reshape(15,3,15,3)
    old_partner=np.trace(tensor,axis1=0,axis2=2)/np.sqrt(15)
    new_partner=np.trace(tensor,axis1=1,axis2=3)/np.sqrt(3)
    joint_return=abs(np.trace(state)/np.sqrt(45))**2
    verify([np.linalg.norm(old_partner)**2,np.linalg.norm(new_partner)**2,joint_return],
           [fresh,fresh,fresh])
    narrow=(state@state.conj().T).reshape(15,3,15,3)
    verify(np.trace(narrow,axis1=1,axis2=3),np.eye(15)/15)
    verify(np.trace(narrow,axis1=0,axis2=2),np.eye(3)/3)
    verify([np.linalg.norm(q@state,'fro')**2 for q in projectors],p)
    # Independent arithmetic bound, insensitive to slight numerical error in z.
    z_fixed=Fraction(cfg['fixed_energy_dual_parameter'])
    worst_mean=Fraction(cfg['declared_conservative_mean_lower'])
    dual=(z_fixed-worst_mean)*sum(Fraction(row['weight'])/(z_fixed-Fraction(row['quadratic_energy']))
                                   for row in old['outcomes'])
    assert dual<Fraction(cfg['source_fidelity_lower_example'])
    acceptance=min(weights/p)
    work=(energy-known)/float(Fraction(cfg['work_quantum_in_Delta']))
    verify(work,[4,-2,-11])
    assert min(4-work)==0 and max(4-work)==15
    return dict(round=2341, input_weight_and_edge_energy=[rounded(weights),rounded(energy)],
                uncorrelated_mean=float(known), registered_excess_mean=target,
                exact_extremum_parameter_z=rounded(z), extremal_sector_weights=rounded(p),
                maximum_original_source_return=rounded(fresh),
                actual_old_new_and_both_partner_return=rounded([np.linalg.norm(old_partner)**2,
                        np.linalg.norm(new_partner)**2,joint_return]),
                coherent_flag_success_given_parent=rounded(acceptance),
                parent_acceptance_given_three_ready_pairs=rounded(15/27),
                whole_preparation_given_all_ready_pairs=rounded(acceptance*15/27),
                final_work_rungs_given_initial_four=rounded(4-work),
                source_bound_for_mean_at_least_5_58=str(dual),
                numeric_source_bound_for_mean_at_least_5_58=rounded(float(dual)),
                neutral_hit_then_original_partner_return_for_two=['1/9','1/9','1/81'],
                neutral_hit_then_original_partner_return_for_three=['1/27','1/27','1/729'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+'\n').encode()
    out=HERE/'results.json'
    if args.check:
        assert raw==out.read_bytes()
    else:
        with out.open('xb') as handle:
            handle.write(raw)
    print('2341', hashlib.sha256(raw).hexdigest()[:12])
