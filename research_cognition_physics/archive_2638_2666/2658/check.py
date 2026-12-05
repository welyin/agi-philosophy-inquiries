"""Calorimetry and recoherent readout on one funded, resonant cut."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def swap_gate(n,i,j,angle,mode='xy'):
    """Ordered addressed single-excitation block in the (10,01) basis."""
    size=2**n
    eye=np.eye(size,dtype=complex)
    c,s=math.cos(angle),math.sin(angle)
    for a in range(size):
        ai=1<<(n-1-i)
        aj=1<<(n-1-j)
        if (a&ai) and not (a&aj):
            b=a^ai^aj
            eye[a,a]=eye[b,b]=c
            if mode=='xy':
                eye[a,b]=eye[b,a]=-1j*s
            else:
                eye[a,b]=s
                eye[b,a]=-s
    return eye


def address_swap(n,i,j):
    p=np.zeros((2**n,2**n))
    a,b=1<<(n-1-i),1<<(n-1-j)
    for k in range(2**n):
        dest=k^a^b if bool(k&a)!=bool(k&b) else k
        p[dest,k]=1
    return p


def marginal(rho,keep):
    n=int(round(math.log2(len(rho))))
    x=rho.reshape((2,)*(2*n))
    for i in sorted(set(range(n))-set(keep),reverse=True):
        x=np.trace(x,axis1=i,axis2=i+n)
        n-=1
    return x.reshape(2**n,2**n)


def occupied(rho,site):
    return float(marginal(rho,[site])[1,1].real)


def density(p):
    return np.diag([1-p,p])


def evolve(u,rho):
    return u@rho@u.conj().T


def entropy(rho):
    p=np.linalg.eigvalsh(rho)
    assert min(p)>-1e-12
    p=p[p>1e-14]
    return -float(p@np.log(p))


def rel(rho,diagonal_ref):
    return -entropy(rho)-float(rho.diagonal().real@np.log(diagonal_ref.diagonal()))


def near(x,y):
    assert abs(x-y)<2e-12,(x,y)


def one(cfg,delta,positive,sign):
    q=float(F(cfg['receiver_occupation']))
    d=float(delta)
    h=q+d
    beta=math.log((1-q)/q)
    # Sites ordered S,R,M,B for source, receiver, memory and travelling bus.
    rho=np.kron(np.kron(np.kron(density(h),density(q)),density(q)),density(0))
    prep=swap_gate(4,0,2,sign*math.pi/4)
    state=evolve(prep,rho)
    before=marginal(state,[1,2])
    s0,r0,m=tuple(occupied(state,i) for i in (0,1,2))
    route=address_swap(4,0,3)
    inward=evolve(route,state)
    contact=swap_gate(4,1,3,math.pi/4)
    after_contact=evolve(contact,inward)
    out=evolve(route,after_contact)
    rm=marginal(out,[1,2])
    r,source=occupied(out,1),occupied(out,0)
    heat=r-r0
    near(heat,occupied(inward,3)-occupied(after_contact,3))
    near(heat,s0-source)
    near(occupied(out,3),0)
    near(m,occupied(out,2))
    near(heat,d/4)
    clean_bus_columns=np.arange(0,16,2)
    direct=swap_gate(4,0,1,math.pi/4)
    assert np.linalg.norm((route@contact@route-direct)[:,clean_bus_columns])<1e-13
    check_contact=evolve(swap_gate(4,0,1,math.pi/4),state)
    assert np.linalg.norm(out-check_contact)<1e-13
    target_z=sign*d/(4*math.sqrt(2))
    z=rm[2,1]
    near(z,target_z)
    partial_transpose=rm.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    ppt=float(np.linalg.eigvalsh(partial_transpose).min())
    assert ppt>0
    rref=density(q)
    fixed=np.kron(rref,rref)
    local=rel(density(r),rref)
    joint=rel(rm,fixed)-rel(before,fixed)
    mi=entropy(density(r))+entropy(density(m))-entropy(rm)
    near(joint,local+mi)
    near(beta*heat,entropy(rm)-entropy(before)+joint)
    near(beta*heat,entropy(density(r))-entropy(rref)+local)
    dephased=np.diag(rm.diagonal().real)
    classical=entropy(density(r))+entropy(density(m))-entropy(dephased)
    coh=entropy(dephased)-entropy(rm)
    near(classical+coh,mi)
    w=3*(1+d)/16
    l=math.sqrt(3)*d/8
    z2=abs(z)**2
    assert z2/w-1e-13<=coh<=z2/(w*(1-(l/w)**2))+1e-13
    ratio=mi/local
    lo=1/(1+d)
    hi=1/(1-4*d*d/3)+8*d*d/3
    assert lo<=ratio<=hi
    secondary=[]
    second_means=[]
    for orientation in (1,-1):
        read=swap_gate(2,0,1,orientation*math.pi/4,mode='real')
        energy=occupied(evolve(read,rm),0)
        classical_energy=occupied(evolve(read,dephased),0)
        near(energy,(r+m)/2+orientation*target_z)
        near(classical_energy,(r+m)/2)
        second_means.append(energy)
        secondary.append(energy-r)
    near(second_means[0]-second_means[1],2*target_z)
    heldout=[]
    for orientation in (1,-1):
        gamma=orientation*math.pi/6
        raw=occupied(evolve(swap_gate(2,0,1,gamma,mode='real'),rm),0)
        prediction=(m-r)*math.sin(gamma)**2+math.sin(2*gamma)*target_z
        near(raw-r,prediction)
        heldout.append(raw-r)
    row={'delta':d,'phase_sign':sign,'funding_fraction_of_original_positive_events':
         float(delta/(positive*(1-F(cfg['receiver_occupation'])))),
         'prepared_hot_occupation':h,'source_before_cut':s0,'source_after_cut':source,
         'receiver_before_cut':r0,'receiver_after_cut':r,'memory_inventory_before_and_after':m,
         'bus_inward_energy_Delta':occupied(inward,3),'bus_outward_energy_Delta':occupied(after_contact,3),
         'net_cut_heat_Delta':heat,'receiver_modular_energy_change':beta*heat,
         'receiver_entropy_change':entropy(density(r))-entropy(rref),
         'receiver_memory_entropy_change':entropy(rm)-entropy(before),
         'relative_entropy_increment_receiver':local,
         'relative_entropy_increment_joint_fixed_reference':joint,
         'mutual_information':mi,'number_readout_mutual_information':classical,
         'partial_transpose_min_eigenvalue':ppt,'coherence_entropy':coh,'coherence_real_10_01':float(z.real),
         'mutual_information_over_local_deficit':ratio,
         'joint_deficit_over_local':joint/local,'ratio_window':[lo,hi],
         'held_out_receiver_probabilities_plus_minus':second_means,
         'held_out_receiver_energy_changes_plus_minus':secondary,
         'dephased_held_out_receiver_probability':(r+m)/2,
         'separate_unbalanced_gate_energy_changes_at_plus_minus_pi_over_6':heldout}
    return row


def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [clean(v) for v in obj]
    if isinstance(obj,float):
        return float(format(obj,'.7g'))
    return obj


def run(cfg):
    pos=F(cfg['positive_source_probability'])
    old_results=json.loads((HERE.parent/'2640'/'results.json').read_text(encoding='utf8'))
    assert pos==F(old_results['ensembles']['A']['plus'])
    q=F(cfg['receiver_occupation'])
    out=[]
    for text in cfg['hot_excesses']:
        delta=F(text)
        assert delta/((1-q)*pos)<=1
        both=[one(cfg,delta,pos,sign) for sign in (1,-1)]
        a,b=both
        for k in ('net_cut_heat_Delta','mutual_information','joint_deficit_over_local'):
            near(a[k],b[k])
        near(a['held_out_receiver_probabilities_plus_minus'][0],
             b['held_out_receiver_probabilities_plus_minus'][1])
        out.append(a)
    p=cfg['read_probability_tolerance']
    systematic=cfg['each_read_absolute_bias']
    count=cfg['trials_per_setting']
    failure=min(1.,6*math.exp(-2*count*p*p))
    min_margin=min(out[0]['held_out_receiver_energy_changes_plus_minus'][0],
                   -out[0]['held_out_receiver_energy_changes_plus_minus'][1])-2*(p+systematic)
    assert min_margin>0 and failure<.003
    return {'round':2658,'fixed_gibbs_beta_Delta':math.log((1-float(q))/float(q)),
            'finite_near_reference_window':{'max_delta':.125,'mutual_over_local_strict_lower':8/9,
            'mutual_over_local_upper':48/47+1/24,'limit_mutual_over_local':1},
            'finite_readout':{'per_setting_trials':count,'three_settings_failure_union_upper':failure,
                              'two_signs_remain_distinct_margin':min_margin},
            'rows_phase_plus':out,
            'phase_minus':'same thermodynamics; interchange the two downstream junction orientations',
            'source_and_bus_check':'unitary on S,R,M,bus matched direct S-R operation before tracing any old register'}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    cfg=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    result=clean(run(cfg))
    raw=(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
    path=HERE/'results.json'
    if parser.parse_args().check:
        assert result==json.loads(path.read_text(encoding='utf8'))
    else:
        path.write_bytes(raw)
    print('2658 PASS',hashlib.sha256(raw).hexdigest()[:12])
    for row in result['rows_phase_plus']:
        print(row['delta'],row['net_cut_heat_Delta'],row['joint_deficit_over_local'],
              row['held_out_receiver_energy_changes_plus_minus'])
