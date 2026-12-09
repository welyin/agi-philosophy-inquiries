"""Build each link stiffness from its eighteen four-colour packets, then propagate the chain."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def bare_counts(d):
    # Empty/full, four single/triple classes, and three complementary pairs.
    return np.array([7-d]+[2+d]*4+[1-d]*3)


def modes_on_bonds(n, springs):
    incidence=np.eye(n)-np.roll(np.eye(n),1,axis=1)
    return np.linalg.eigvalsh((incidence.T*springs)@incidence)


def evaluate(cfg):
    w=np.array([[0,0,0,0],*np.eye(4),[1,1,0,0],[1,0,1,0],[1,0,0,1]])
    basis=np.array([[1,-1,0,0],[1,1,-1,-1],[0,0,1,-1]],float)
    basis/=np.linalg.norm(basis,axis=1)[:,None]
    proj=w@basis.T
    H=np.array(cfg['source'])
    t=cfg['hopping']
    I=cfg['inertia']
    n=cfg['periodic_sites']
    rows=[]
    for frac in cfg['flux_over_pi']:
        h=np.pi*frac; c=np.cos(h/4); mean=2+c; a=(c-1)/2
        ks=[]; energies=[]; forces=[]
        for d in (1,-1,0):
            count=bare_counts(d)
            assert sum(count)==18 and min(count)>=0
            z=w@H*h/4
            M=(proj.T*(count*np.cos(z)))@proj
            np.testing.assert_allclose(M,np.diag([M[0,0],mean+d*a,mean-2*d*a]),atol=2e-14)
            K=M*t/8
            ks.append(np.diag(K)[1:])
            energies.append(float(2*t*(count@(1-np.cos(z)))))
            forces.append((t/2*(proj.T@(count*np.sin(z)))).tolist())
        np.testing.assert_allclose(energies,energies[0],atol=2e-14)
        np.testing.assert_allclose(forces,np.tile(forces[0],(3,1)),atol=2e-14)
        k1,k2,uniform=ks
        K=2*k1*k2/(k1+k2)
        speed=cfg['spacing']*np.sqrt(K/I)
        differential=(K[0]-K[1])/(3*t/8)
        np.testing.assert_allclose(differential,(1-c)**2/(4*mean),atol=2e-15)
        branch_edges=[]; fundamental=[]; phase=[]
        k=cfg['twist_mode']*2*np.pi/n
        for j in (0,1):
            train=np.resize([k1[j],k2[j]],n)
            direct=modes_on_bonds(n,train)
            wave=np.arange(n//2)*2*np.pi/n
            A,B=k1[j],k2[j]
            root=np.sqrt((A-B)**2+4*A*B*np.cos(wave)**2)
            table=np.sort(np.r_[A+B-root,A+B+root])
            np.testing.assert_allclose(direct,table,atol=8e-14)
            omega=math.sqrt((A+B-math.sqrt((A-B)**2+4*A*B*math.cos(k)**2))/I)
            branch_edges.append((np.sqrt([2*min(A,B)/I,2*max(A,B)/I])).tolist())
            fundamental.append(omega)
            phase.append(omega/k)
        rows.append(dict(h_over_pi=frac,energy_per_link_above_zero=energies[0],
                         derivatives_H_unit_P_Q=forces[0],K_A=k1.tolist(),K_B=k2.tolist(),
                         uniform_K=uniform.tolist(),series_K=K.tolist(),speed=speed.tolist(),
                         normalized_signed_stiffness=differential,
                         speed_difference_over_zero=float((speed[0]-speed[1])/math.sqrt(3*t/(8*I))),
                         zone_edge_gaps=branch_edges,mode_frequency=fundamental,mode_phase_speed=phase))
    L=cfg['independent_links_for_cut']
    blanks=[]
    for size in cfg['carriers_per_bond']:
        prob=(7/18)**size
        blanks.append(dict(M=size,entirely_neutral_probability=prob,
                           probability_at_least_one_blank=-math.expm1(L*math.log1p(-prob))))
    return dict(rows=rows,blind_neutral_cuts=blanks)


def validate(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: validate(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b): validate(x,y)
    else: np.testing.assert_allclose(a,b,rtol=1e-11,atol=2e-13)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    res=evaluate(json.loads((here/'inputs.json').read_text(encoding='utf8')))
    path=here/'results.json'
    if args.check: validate(res,json.loads(path.read_text(encoding='utf8')))
    else: path.write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
