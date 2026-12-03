"""Stationary unknown code, the two recoil rails and its actual stationary partner."""
import argparse
import itertools
import json
from math import hypot, sqrt
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent
MOM = (0, -1, 1)


def calculate():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    old=json.loads((HERE/cfg['source']).read_bytes())
    mass=json.loads((HERE/cfg['mass_origin']).read_bytes())
    M, m = mass['central_add_mass'], old['light_mass']
    P=cfg['target_momentum']
    states=list(itertools.product(range(3),MOM,MOM,MOM,range(2)))
    address={state:i for i,state in enumerate(states)}
    perm=list(range(len(states)))
    for s in range(2):
        sign=2*s-1
        for b,r in itertools.product(MOM,range(2)):
            pre=address[s,0,sign,b,r]
            post=address[2,sign,0,b,r]
            perm[pre],perm[post]=post,pre
    for i,(x,h,a,b,r) in enumerate(states):
        y,h2,a2,b2,r2=states[perm[i]]
        assert h+a+b == h2+a2+b2 and r==r2 and perm[perm[i]]==i
        assert abs(sum(hypot(M,P*k) for k in (h,a,b))-sum(hypot(M,P*k) for k in (h2,a2,b2))) < 1e-13
    kinetic=lambda mass: hypot(mass,P)-mass
    shell_cost=kinetic(M)
    min_opposite_energy_difference=hypot(M,3)-hypot(M,1)
    # Use a Bell input, and the two-rail state in a single total energy/momentum sector.
    psi=np.zeros(len(states),dtype=complex)
    for s,u in itertools.product(range(2),(-1,1)):
        psi[address[s,0,u,-u,s]]=0.5
    moved=psi[perm]
    moved=np.array([amp if x==2 else 0 for amp,(x,h,a,b,r) in zip(moved,states)])
    first=float(np.vdot(moved,moved).real)
    assert abs(first-.5)<1e-14
    # B retains the conjugate branch, so H alone at the intermediate port is dephased.
    pair_matrix=moved.reshape(3,3,3,3,2).transpose(1,4,0,2,3).reshape(6,-1)
    reduced=pair_matrix @ pair_matrix.conj().T/first
    target=np.zeros(6)
    target[MOM.index(-1)*2]=target[MOM.index(1)*2+1]=1/sqrt(2)
    mid_fidelity=float((target@reduced@target).real)
    assert abs(mid_fidelity-.5)<1e-14
    eta=old['predictions']['common_addition']['one_selected_pair']
    returned=(eta*moved)[perm]  # the two real passages have amplitude magnitude eta
    branch_vectors=[]
    for rail_sign in (-1,1):
        v=np.array([[returned[address[x,0,rail_sign,-rail_sign,r]] for r in (0,1)] for x in (0,1)])
        branch_vectors.append(v)
    bell=np.eye(2)/sqrt(2)
    fix=np.diag([1.,-1.])
    rows=[]
    for coherence in (1.,.5,0.):
        # An unread sign tag with this overlap is a mixture of even and odd relative phases.
        successful=0.
        verified=0.
        for phase, probability in ((1,(1+coherence)/2),(-1,(1-coherence)/2)):
            for page in (-1,1):
                out=(branch_vectors[0]+page*phase*branch_vectors[1])/sqrt(2)
                successful+=probability*np.vdot(out,out).real
                corrected=out if page==1 else fix@out
                verified+=probability*abs(np.vdot(bell,corrected))**2
        assert abs(successful-first*eta**2)<1e-13
        assert abs(verified/successful-(1+coherence)/2)<1e-13
        rows.append(dict(unread_sign_tag_overlap=coherence,
                         all_ready_trials_stationary_return=round(successful,10),
                         conditional_stationary_partner_fidelity=round(verified/successful,9),
                         joint_original_partner_return=round(verified,10)))
    return dict(equal_mass_each_initial_rail_kinetic=round(shell_cost,9),
                light_instead_of_equal_mass_zero_final_recoil_energy_mismatch=round(kinetic(m)-shell_cost,9),
                nearest_nonzero_integer_final_recoil_branch_energy_difference=round(min_opposite_energy_difference,9),
                first_loading_probability=first, intermediate_parent_and_old_partner_fidelity_without_B=round(mid_fidelity,9),
                inherited_one_pass_probability=eta, real_returns=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    raw=json.dumps(calculate(),indent=2)+'\n'
    dest=HERE/'results.json'
    if parser.parse_args().check:
        assert dest.read_text(encoding='utf8')==raw
    else:
        dest.write_text(raw,encoding='utf8')
    print('stationary parent, four-momentum support and shared recoil verified')
