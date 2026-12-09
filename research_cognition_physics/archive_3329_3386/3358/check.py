"""Direct finite-register coherent echo of the generated four-colour matter."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


def evaluate(cfg):
    t=cfg['hopping']
    axes=np.asarray(cfg['rail_axis'])
    p=(1+axes[2]/np.linalg.norm(axes))/2
    q=p*(1-p)
    sub=np.array([[int(i in s) for i in range(4)]
                  for k in range(5) for s in combinations(range(4),k)])
    weights=p**sub.sum(axis=1)*(1-p)**(4-sub.sum(axis=1))
    h=math.pi*cfg['h_over_pi']
    H,P,Q=[np.asarray(cfg[k],float) for k in ('source','P','Q_integer')]
    Q/=np.linalg.norm(Q)
    s=cfg['probe_P_angle']
    # Equal signed increments: an active mixed pair has twice the absolute single's energy change.
    sQ=4*math.sqrt(2)*math.acos(1-2*(1-math.cos(s/8)))
    d=4*t*(math.cos(h/4)-1)*(1-math.cos(s/8))
    left=[h*H+s*P,h*H-s*P,sQ*Q,-sQ*Q]
    right=[h*H+sQ*Q,h*H-sQ*Q,s*P,-s*P]
    def spectrum(schedule):
        # k=0 uniform orbital; all fermion sectors retained in a basis orthogonal in b.
        return np.array([-2*t*np.cos(sub@field/4) for field in schedule])
    leftE,rightE=spectrum(left),spectrum(right)
    land=leftE.sum(axis=0)-rightE.sum(axis=0)
    ticks=np.rint(land/d).astype(int)
    np.testing.assert_allclose(land,d*ticks,atol=1e-14)
    probs=[sum(weights[ticks==val]) for val in (-2,0,1)]
    np.testing.assert_allclose(probs,[1/9,2/3,2/9],atol=1e-14)
    zero=-2*t*np.ones(len(weights))
    # Sequential quenches do work; both arms end on the original Hamiltonian.
    work=[]
    for energy in (leftE,rightE):
        steps=np.diff(np.vstack([zero,energy,zero]),axis=0)
        assert np.max(np.abs(steps.sum(axis=0)))<1e-13
        work.append(dict(worst_one_switch=float(abs(steps).max()),
                         summed_positive_mean=float(np.sum(np.maximum(steps,0)@weights))))
    D=(np.cos(h*(sub@H)/4)-1)*((sub@P)**2-(sub@Q)**2)/q
    var=weights@D**2-(weights@D)**2
    assert abs(weights@D)<1e-14 and abs(var-1.5*(1-np.cos(h/4))**2)<1e-14
    tau=math.pi/abs(d)
    time_noise_sensitivity=tau*np.max(np.sum(abs(leftE-rightE),axis=0))
    rows=[]
    for a in (.25,.5,1.,2.):
        # Two coherent path amplitudes and four-particle partner; do not reduce the state before readout.
        ketL=np.sqrt(weights)*np.exp(-1j*a*tau*leftE.sum(axis=0))
        ketR=np.sqrt(weights)*np.exp(-1j*a*tau*rightE.sum(axis=0))
        overlap=np.vdot(ketR,ketL)
        pdark=np.linalg.norm((ketL-ketR)/2)**2
        assert abs(pdark-(1-overlap.real)/2)<2e-12
        rows.append(dict(time_over_tau=a,visibility=float(abs(overlap)),
                         overlap_real=float(overlap.real),overlap_imag=float(overlap.imag),
                         dark_probability=float(pdark)))
    eps=cfg['target_signed_split']
    # Finite independent population, Bernstein for |sample mean| via the population variance and max.
    N_rms=math.ceil(var/eps**2)
    N_high=math.ceil(2*(var+np.max(abs(D))*eps/3)*math.log(2/cfg['confidence_failure'])/eps**2)
    return dict(p=p,Q_angle=sQ,energy_unit_d=d,standing_time_per_setting=tau,total_holding_time=4*tau,
                category_probabilities=probs, synchronized_dwell_sensitivity=time_noise_sensitivity,zero_mean=float(weights@D),rms_one=float(math.sqrt(var)),
                rms_carriers=N_rms,confidence_carriers=N_high,work_arms=work,readings=rows,
                rms_by_count=[math.sqrt(var/n) for n in cfg['carrier_counts']],
                min_principal_branch_margin=math.pi-max(abs(sub@X).max() for X in left+right))


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): verify(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=3e-12)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    res=evaluate(json.loads((here/'inputs.json').read_text(encoding='utf8')))
    path=here/'results.json'
    if args.check: verify(res,json.loads(path.read_text(encoding='utf8')))
    else: path.write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
