"""Resolve the energy of the fused shell, its finite work store and its physical copy test."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
STAGE=HERE.parent


def check(a,b):
    np.testing.assert_allclose(a,b,atol=4e-11,rtol=0)


def value(x):
    return round(float(np.real(x)),10) or 0.


def dephase(rho,blocks):
    return sum(p@rho@p for p in blocks)


def run():
    proto=json.loads((HERE/'inputs.json').read_bytes())
    spin=runpy.run_path(str(HERE/proto['singlets']))
    four,six=[spin['singlet_basis'](n) for n in [4,6]]
    glue=runpy.run_path(str(HERE/proto['fusion']))['fusion_map'](four,six)
    previous=runpy.run_path(str(STAGE/'../archive_1818_1854/1853/check.py'))
    m2,_,_,_,_,d,*_=previous['physical_basis']()
    eye=np.eye(5)
    x=eye-d
    k=2*math.sqrt(1+m2)
    gap=2*math.sqrt((1+proto['strain'])**-2+m2)
    delta=k-gap
    beta=math.log(2.5)/k
    ratio=math.exp(-beta*delta)
    target=(x+ratio*d)/(4+ratio)
    dep_agg=np.zeros((5,5),complex)
    coef=2*(1-ratio)
    successes=[]
    ordinary=[]
    for pair in itertools.combinations(range(1,6),2):
        sides=(0,)+pair
        legs=sides+tuple(j for j in range(6) if j not in sides)
        U=six.conj().T@(six@glue).reshape([2]*6+[4]).transpose(
            (*np.argsort(legs),6)).reshape(64,4)
        P=U@U.conj().T
        a=np.trace((eye-P)@d).real
        if abs(a)<1e-8:
            sub=P-coef*d
        else:
            check(a,1/3)
            sub=P
            ordinary.append((sides,U))
        dep_agg+=dephase(sub,[x,d])/40
        successes.append(np.trace(sub).real/4)
    accepted=np.mean(successes)
    check(len(ordinary),6)
    check(dep_agg/accepted,target)
    route,U=ordinary[0]
    P=U@U.conj().T
    rho=P/4
    masked=dephase(rho,[x,d])
    dim=5
    swap=np.eye(dim**2).reshape(dim,dim,dim**2).transpose(1,0,2).reshape(dim**2,dim**2)
    h=gap*x+k*d
    total_h=np.kron(h,eye)+np.kron(eye,h)
    check(total_h@swap,swap@total_h)
    both=np.kron(rho,rho)
    two_x=np.kron(x,x)
    one_x=np.kron(x,d)+np.kron(d,x)
    no_x=np.kron(d,d)
    # Orthogonal energy rungs for zero, one, two transfers of delta.
    shared=dephase(both,[no_x,one_x,two_x])
    distinct=np.kron(masked,masked)
    measured_mid=dephase(shared,[np.kron(d,eye),np.kron(x,eye)])
    check(measured_mid,distinct)
    for tr in [0,1]:
        check(np.trace(shared.reshape(dim,dim,dim,dim),axis1=tr,axis2=tr+2),masked)
    native=runpy.run_path(str(STAGE/'../archive_1818_1854/1854'/'independent_check.py'))['native_swap_read']
    reader=runpy.run_path(str(STAGE/'../archive_1818_1854/1850'/'independent_check.py'))['x_reader']()
    heat0,heat1=runpy.run_path(str(STAGE/'../archive_1818_1854/1850'/'check.py'))['material_readout']()
    diagnostics={}
    for name,pair,expected in [('independent_ideal',both,1/4),('separate_weights',distinct,2/9),
                               ('shared_weight_no_intermediate_read',shared,1/4),
                               ('shared_weight_read_midway',measured_mid,2/9)]:
        signal=native(pair,swap,reader)
        check(signal,expected)
        diagnostics[name]=dict(swap_signal=value(signal),x_plus_given_two_gluings=value((1+signal)/2),
                               old_heat_reader_in_its_own_gap=value(heat0+(heat1-heat0)*(1-signal)/2))
    ladder_cases=[]
    for L in [1,2,3,5,10]:
        # Index L is an empty spare rung, needed for the top upward transition.
        up=np.diag(np.ones(L),-1)
        blank=np.eye(L+1)[:,:L]
        source=np.sin(np.pi*np.arange(1,L+1)/(L+1))
        source/=np.linalg.norm(source)
        lift=up@blank
        g=np.vdot(blank@source,lift@source)
        check(g,math.cos(math.pi/(L+1)))
        out=masked+g*(x@rho@d+d@rho@x)
        pure=np.trace(out@out).real
        check(pure,1/4-(1-g*g)/36)
        # Exact, explicitly separate completion flags for an unaltered copy.
        flat=np.ones(L)/math.sqrt(L)
        kept=np.diag([0.]+[1.]*(L-1)+[0.])
        check(kept@lift@flat,kept@blank@flat)
        ok=np.linalg.norm(kept@lift@flat)**2
        check(ok,1-1/L)
        # Isometry on every logical superposition, including a retained partner.
        gate=np.kron(x@U,lift)+np.kron(d@U,blank)
        check(gate.conj().T@gate,np.eye(4*L))
        ein=np.kron(np.eye(4),np.diag(k+delta*np.arange(L)))
        eout=np.kron(h,np.eye(L+1))+np.kron(eye,np.diag(delta*np.arange(L+1)))
        check(eout@gate,gate@ein)
        ladder_cases.append(dict(occupied_rungs=L,physical_rungs_including_spare=L+1,
                                 sharp_coherence=value(g),best_independent_two_copy_purity=value(pure),
                                 exact_postselected_conditional_on_seam=value(ok)))
    p44=(1+.6)/4
    return dict(route_one_based=[i+1 for i in route],number_of_ordinary_routes=6,
                gap_excess_in_kg_units=value(delta),ensemble_admission=value(accepted),
                accepted_singlet_given_four_four=value(accepted/4),
                dark_population_in_accepted_total=value(np.trace(target@d)),
                work_store_gain_per_accepted_shell_relative_to_unsplit=value(delta*np.trace(target@x)),
                comparison_dark_population_conditional_on_ordinary_route=value(np.trace(d@rho)),
                readings=diagnostics,selected_two_successes_prob_given_two_44="1/16",
                selected_two_successes_prob_if_sector_history_c_0p6=value((p44/4)**2),
                two_independent_same_ordinary_route_and_seam_given_two_44=value(6/10**2/16),
                trials_plus_event_difference_if_two_given_routes_two_44=value(1/16/72),
                finite_ladders=ladder_cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    arg=parser.parse_args()
    output=HERE/'independent_results.json'
    answer=run()
    if arg.check:
        if answer!=json.loads(output.read_bytes()):
            raise ValueError('1857 saved energy/record comparison differs')
        print('1857 independent PASS',hashlib.sha256(output.read_bytes()).hexdigest()[:12])
    else:
        output.write_text(json.dumps(answer,indent=2)+'\n',encoding='utf8')
