"""A partnered four-level work receiver, two paid opposed loads and a finite exterior probe."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def get(name):
    return json.loads((HERE/name).read_bytes())


def tidy(x):
    y=round(float(x),12)
    return y if y else 0.


def old_binding():
    words=list(permutations(range(3)))
    v,w=words[:2]
    ey=np.eye(6)
    sym=np.ones(6)/sqrt(6)
    anti=np.array([(-1)**sum(a>b for i,a in enumerate(z) for b in z[i+1:])
                   for z in words])/sqrt(6)
    s,e=np.outer(sym,sym),np.outer(anti,anti)
    mid=ey-s-e
    bank=np.eye(4)
    def pulse(pattern,i,j):
        d=np.diag([sum(x==y for x,y in zip(z,pattern))-1 for z in words])
        h=np.kron(mid@d@s+e@d@mid,np.outer(bank[:,j],bank[:,i]))
        k=h+h.T
        return np.eye(24)-1j*k-k@k
    unitary=pulse(v,1,3)@pulse(w,0,2)@pulse(v,0,1)
    start=np.kron(ey[:,:2],bank[:,:1])
    end=unitary@start
    encode=np.kron(anti.reshape(1,-1),bank)@end
    np.testing.assert_allclose(end,np.kron(anti.reshape(-1,1),encode),atol=3e-15)
    predicted=np.array([[1,-1],[-2j,0],[0,2j],[-1,-1]])/sqrt(6)
    np.testing.assert_allclose(encode,predicted,atol=2e-15)
    return start,unitary,encode


def source_load(cfg):
    bits=list(product([0,1],repeat=4))
    e0=bits.index((0,0,0,0))
    a,b=bits.index((1,1,0,0)),bits.index((0,0,1,1))
    work=cfg['work_levels_in_J']
    energy=np.array([w+sum(z)*cfg['load_per_excited_shuttle_in_J'] for w in work for z in bits])
    h=np.zeros((64,64))
    for j,pair in ((1,a),(2,b)):
        h[16*j+e0,pair]=h[pair,16*j+e0]=1
    np.testing.assert_allclose((energy[:,None]-energy[None,:])*h,0.)
    u=np.eye(64)-1j*h-h@h
    source=np.kron(np.eye(4),np.eye(16)[:,0:1])
    loaded=u@source
    directions=np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)])
    for j in range(4):
        branch=int(np.argmax(abs(loaded[:,j])))
        occupancy=np.array(bits[branch%16])
        np.testing.assert_allclose(occupancy@directions,0.)
        assert sum(occupancy)==(2 if j in [1,2] else 0)
        assert energy[branch]==work[j]
    np.testing.assert_allclose(u.conj().T@loaded,source)
    return bits,loaded


def kernel(R):
    return R/(R*R-1)-1/sqrt(R*R+1)


def matter_test(phi,R=2.):
    # Each active pair carries two equal halves. Include the central 6J class too.
    bits,loaded=source_load(get("inputs.json"))
    paths=np.array([[0,R,0],[R,0,0]],float)
    sites=np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)])
    greens=1/np.linalg.norm(paths[:,None,:]-sites[None,:,:],axis=2)
    weights=[]
    for j in range(4):
        dest=np.argmax(abs(loaded[:,j]))
        weights.append(greens @ (np.array(bits[dest%16])/2)+(dest//16==3)*2/R)
    weights=np.array(weights)
    sign=np.array([0,1,-1,0])
    np.testing.assert_allclose(weights[:,1]-weights[:,0],kernel(R)*sign,atol=2e-15)
    # Calibrate bank-only branch phases independently. Geometric differential remains.
    phase=np.exp(1j*phi*(weights-weights.mean(axis=1,keepdims=True))/kernel(R))
    start,old_u,encode=old_binding()
    old_psi=(old_u@start).reshape(6,4,2)/sqrt(2)
    pre=old_psi[:,:,:,None]*phase[None,:,None,:]/sqrt(2)
    probe_y=np.array([[0,-1j],[1j,0]])
    ref_z=np.diag([1,-1])
    zyp=np.einsum('awrp,rs,pq,awsq->',pre.conj(),ref_z,probe_y,pre).real
    assert abs(zyp-(2/3)*sin(phi))<2e-14
    bell_start=start/sqrt(2)
    identity=np.eye(4)
    marks=[np.ones(4), identity[[0,3]].sum(axis=0),identity[1],identity[2]]
    # Compare every probe density matrix conditioned on a real Z read of the
    # old partner, including its absolute probability, before testing the reverse.
    def grouped_probe(markers, ref):
        result=np.zeros((2,2),dtype=complex)
        for marker in markers:
            partial=pre[:,:,ref,:]*marker[None,:,None]
            result+=np.einsum('awp,awq->pq',partial,partial.conj())
        return result
    for ref in (0,1):
        np.testing.assert_allclose(grouped_probe(marks[:1],ref),grouped_probe(marks[1:],ref),
                                   atol=2e-14)
    def return_overlap(groups, correct):
        score=0.
        for k in range(2):
            corr=np.conj(phase[:,k]) if correct else np.ones(4)
            for mark in groups:
                post=(pre[:,:,:,k]*(mark*corr)[None,:,None]).reshape(24,2)
                recovered=old_u.conj().T@post
                score+=abs(np.vdot(bell_start,recovered))**2
        return float(score)
    no_feedback=return_overlap(marks[:1],False)
    restored=return_overlap(marks[:1],True)
    recorded=return_overlap(marks[1:],True)
    np.testing.assert_allclose([no_feedback,restored,recorded],
                               [((1+2*cos(phi/2))/3)**2,1.,1/3],atol=3e-14)
    outer=encode[[0,3]]
    np.testing.assert_allclose(outer.conj().T @ outer,np.eye(2)/3,atol=2e-15)
    return {"Z_old_partner_times_external_Y":tidy(zyp),
            "coherent_physical_Bell_word_empty_bank_return_before_correction":tidy(no_feedback),
            "after_path_mark_and_paid_phase_feedback":tidy(restored),
            "same_feedback_with_inaccessible_copy_of_three_source_classes":tidy(recorded),
            "upper_if_arbitrary_local_recovery_on_any_recorded_source":tidy(2/3)}


def run():
    c=get('inputs.json')
    previous=get(c['old_work_isometry'])
    inventory=get(c['old_tree'])
    ready=Fraction(previous['old_tree_explicit_weak_loader_and_three_pulse_binding'])
    assert ready==Fraction(inventory['ordered_and_parent_ready'])/2
    assert previous['receiver_levels_J']==c['work_levels_in_J']
    _,_,encode=old_binding()
    probs=np.sum(abs(encode)**2,axis=1)/2
    np.testing.assert_allclose(probs,[float(Fraction(v)) for v in previous['event_bank_probabilities_for_an_untouched_Bell_reference']])
    r0,*other=c['outer_radii_over_d']; phi=c['normalized_reference_phase_at_first_radius']
    normalized=[]
    for r in [r0]+other:
        rel=kernel(r)/kernel(r0)
        item=matter_test(phi*rel,r)
        normalized.append({"R_over_d":r,"kernel_times_d":tidy(kernel(r)),
                           "phase_relative_to_first_radius":tidy(rel),**item,
                           "uncut_signed_partner_probe_read_per_root":tidy(float(ready)*item["Z_old_partner_times_external_Y"])})
    # A reversible example of distinct real peak debts in a common three-level
    # store; rest energy 8J per empty shuttle, beta=3/5, gamma-1=1/4.
    peak=[Fraction(4*8,4),Fraction(4*8+3,4)]
    funded=max(peak)
    remaining=[funded-cost for cost in peak]
    assert all(rest+cost==funded and rest>=0 for rest,cost in zip(remaining,peak))
    p=c['separate_SI_example']
    C,G,h=p['c'],p['newton_G'],p['planck_h']
    energy=3*h*p['J_over_h_Hz']
    mass=energy/C**2
    d,m,base,v,T=[p[k] for k in ['d_m','probe_mass_kg','one_shuttle_base_mass_kg','shuttle_speed_m_s','rest_hold_seconds']]
    beta=v/C
    inv_gamma=sqrt(1-beta*beta)
    gamma_minus_one=beta**2/(inv_gamma*(1+inv_gamma))
    meter_phase=G*m*mass*T*(kernel(r0)/d)/(h/(2*pi))
    return {"round":2300,"old_tree_weak_load_all_root_rate":str(ready),
            "true_two_shuttle_load_probability_all_root":str(ready*Fraction(2,3)),
            "finite_drive_spectrum_example_J":{"initial":str(funded),
                 "peak_debts_outer_mid":[str(x) for x in peak],
                 "moving_store_outer_mid":[str(x) for x in remaining]},
            "class_weights_outer_x_y":["1/3","1/3","1/3"],
            "normalized_clock_and_geometry_examples_not_SI_claims":normalized,
            "SI_material_example":{"mid_work_four_momentum_energy_J":energy,"matched_active_mass_kg":mass,
                   "common_peak_four_shuttle_kinetic_work_J":gamma_minus_one*4*base*C*C,
                   "additional_peak_if_mid_bank_J":gamma_minus_one*energy,
                   "single_span_transit_seconds":d/v,
                   "differential_phase_per_1s_hold_rad":meter_phase,
                   "signed_signal_per_loaded_Bell_packet":2*sin(meter_phase)/3,
                   "unit_SNR_independent_loaded_pairs_for_bounded_binary_read":(3/(2*sin(meter_phase)))**2}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(),indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=data: raise SystemExit("Changed spatial source, phase or physical return.")
    else:
        target.write_bytes(data)
    print("2300",sha256(data).hexdigest()[:12])
