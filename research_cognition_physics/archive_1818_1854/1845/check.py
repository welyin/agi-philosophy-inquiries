"""Local recoil and shared records of the archived counterpropagating pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
OUT=HERE/"results.json"


def close(a,b):
    np.testing.assert_allclose(a,b,atol=3e-11,rtol=0)


def tidy(x):
    value=round(float(np.real(x)),10)
    return value if value else 0.


def density_tensor(four):
    return np.outer(four,four)/four[0]


def records_from_original_pair():
    emission=runpy.run_path(str(HERE/CFG["release_code"]))
    close(emission["CFG"]["directional_energy_resolution_in_gap_units"],
          CFG["before_direction_read_absolute_budget"])
    predecessor=runpy.run_path(str(emission["HERE"]/emission["CFG"]["source"]))
    gamma,live,original,h,t,_,_=predecessor["prep"]()
    route=np.kron(emission["converter"](),np.eye(7))@original["unitary"](h,CFG["boundary_clock_multiple"]*t)
    sigma=np.diag([.25,.25,.1,.1,.1,.1,.1])
    # Embedding of KG vacuum, x pair, y pair into the two spatially named on-shell ports.
    handoff=np.zeros((9,3))
    for i in range(3):
        handoff[3*i+i,i]=1.
    close(handoff.T@handoff,np.eye(3))
    reported={}
    for lam in (-1,0,1):
        rho=route@np.kron(gamma+lam*(live-gamma),sigma)@route.conj().T
        joint=rho.reshape(3,7,3,7)
        rows=[]
        for block in (slice(0,2),slice(2,7)):
            field=np.trace(joint[:,block,:,block],axis1=1,axis2=3)
            terminals=(handoff@field@handoff.T).reshape(3,3,3,3)
            same_axis=np.einsum("ijij->ij",terminals).real
            close(same_axis,np.diag(np.diag(field).real))
            rows.append(np.diag(same_axis))
        close(np.sum(rows),1)
        reported[lam]=np.array(rows)
    # Offdiagonal axis information is retained globally; either marginal has no such entry.
    cross=np.outer(handoff[:,1],handoff[:,2]).reshape(3,3,3,3)
    close(np.trace(cross,axis1=1,axis2=3),0)
    close(cross[1,1,2,2],1)
    return reported


def next_choices():
    path=(HERE/CFG["feedback_code"]).resolve()
    sys.path.insert(0,str(path.parent))
    try:
        feedback=runpy.run_path(str(path))
    finally:
        sys.path.pop(0)
    positive=[]
    for old in (0,1):
        state=np.zeros((2,)*4,complex)
        state[old,:,0,0]=feedback["PLUS"]
        out=feedback["issue_reading"](state,0.,0,(2,3))
        probs=np.abs(out)**2
        close(probs[1-old].sum(),0)
        close(probs[:,:,0,1].sum()+probs[:,:,1,0].sum(),0)
        positive.append(probs[:,:,0,0].sum())
    close(positive,[1.,.5])
    return np.array(positive)


def local_gate(bare,omega,p,axes):
    # Each carrier sector supplies incoming particle+ready and captured states.
    # Both have the same local energy and momentum; vacuum/ready stays unchanged.
    q=np.vstack([np.r_[bare,0,0,0],*[np.r_[bare+omega,p*n] for n in axes],
                 *[np.r_[bare+omega,p*n] for n in axes]])
    h=np.zeros((5,5))
    h[3,1]=h[1,3]=h[4,2]=h[2,4]=1.
    for column in q.T:
        close(column[:,None]*h,h*column[None,:])
    gate=np.eye(5)-1j*h-h@h
    close(gate.conj().T@gate,np.eye(5))
    close(np.abs(gate[[3,4],[1,2]]),1.)


def competing_tensor(bare,omega,p,q,unit,mirror):
    rest=np.r_[bare,0,0,0]
    total=np.zeros((4,4))
    masses=[]
    for sign in (-1,1):
        n=sign*unit
        photon=np.r_[q,q*mirror*np.cross([0,0,1],n)]
        incident=rest+np.r_[omega,p*n]
        saved=incident-photon
        close(saved+photon,incident)
        close(photon[0]**2-photon[1:]@photon[1:],0)
        masses.append(math.sqrt(saved[0]**2-saved[1:]@saved[1:]))
        total+=density_tensor(saved)+density_tensor(photon)
    close(masses[0],masses[1])
    return total,masses[0]


def open_resonance(wait_over_loading):
    b=wait_over_loading
    x=math.log1p(1/b)
    def accept(width_times_loading):
        return -math.expm1(-width_times_loading)*math.exp(-b*width_times_loading)
    best=accept(x)
    close(best,b**b/(1+b)**(b+1))
    assert accept(.999*x)<best and accept(1.001*x)<best
    # Two disjoint ports applied to a single photon/quantum at each. The joint
    # success effect has norm equal to the product, also for correlated envelopes.
    return {"delay_over_loading":b,"optimal_rate_times_loading":tidy(x),
            "single_record":tidy(best),"joint_record_if_emitted":tidy(best**2),
            "all_cycle_joint_record":tidy((4/9)*best**2)}


def run():
    bare=float(CFG["receiver_rest_mass"])
    m,p=CFG["old_mass_and_abs_momentum"]
    omega=math.hypot(m,p)
    gap=2*omega
    e=bare+omega
    invariant=math.sqrt(e*e-p*p)
    delta=invariant-bare
    kinetic=e-invariant
    retained=omega/e
    close(invariant**2,bare**2+2*bare*omega+m*m)
    close(kinetic,p*p/(e+invariant))
    close(retained,2*omega*(omega-delta)/(p*p+(omega-delta)**2))
    close(bare,(delta**2-m*m)/(2*(omega-delta)))
    axes=np.array(CFG["receiver_axes"],float)
    local_gate(bare,omega,p,axes)
    local_gate(bare,omega,p,-axes)
    unit=np.array(CFG["oblique_directions"],float)
    unit/=np.linalg.norm(unit,axis=1)[:,None]
    ks=np.column_stack((np.ones(2),-unit))
    rest=np.r_[bare,0,0,0]
    r_tensor=2*density_tensor(rest)
    def nulls(tensor):
        return np.einsum("ka,ab,kb->k",ks,tensor,ks)/gap
    before=[]
    after=[]
    for a in axes:
        waves=[np.r_[omega,sign*p*a] for sign in (-1,1)]
        before.append(r_tensor+sum(map(density_tensor,waves)))
        after.append(sum(density_tensor(rest+w) for w in waves))
        close(after[-1][0],before[-1][0])
        close(after[-1][1:,1:],retained*before[-1][1:,1:])
        for w in waves:
            close((rest+w)[0]**2-np.dot(w[1:],w[1:]),invariant**2)
    archives=json.loads((HERE/CFG["old_readings"]).read_bytes())["rows"]
    zeros=records_from_original_pair()
    hidden_q=CFG["lost_massless_quantum_energy_per_hit"]
    outcomes={}
    feedback=next_choices()
    for lam,joint in zeros.items():
        rates=joint.sum(axis=0)
        summary=[]
        for candidates in (before,after):
            tensor=rates[0]*r_tensor+sum(r*t for r,t in zip(rates[1:],candidates))
            summary.append(nulls(tensor))
        old,new=[v[0]-v[1] for v in summary]
        close(round(old,10),archives[f"t2_lambda{lam}"]["two_oblique_difference_over_gap"])
        close(new,retained*old)
        if lam:
            assert abs(new)>4*CFG["after_direction_read_absolute_budget"]
        competitors=[]
        for mirror in (-1,1):
            tensors=[competing_tensor(bare,omega,p,hidden_q,a,mirror) for a in axes]
            tensor=rates[0]*r_tensor+sum(r*t[0] for r,t in zip(rates[1:],tensors))
            close(tensor[0,0],2*bare+rates[1:].sum()*gap)
            close(tensor[0,1:],0)
            competitors.append({"rotation_sign":mirror,"all_trial_full_shear_over_gap":tidy(tensor[1,2]/gap),
                                "total_spatial_trace_over_gap":tidy(np.trace(tensor[1:,1:])/gap),
                                "receiver_mass":tidy(tensors[0][1])})
        close(competitors[0]["receiver_mass"],competitors[1]["receiver_mass"])
        close(competitors[0]["total_spatial_trace_over_gap"],competitors[1]["total_spatial_trace_over_gap"])
        close(competitors[0]["all_trial_full_shear_over_gap"],-competitors[1]["all_trial_full_shear_over_gap"])
        outcomes[str(lam)]={"boundary_four_six_by_both_no_record_x_y":np.round(joint,10).tolist(),
                            "all_trial_nulls_over_gap_before_after":[list(map(tidy,row)) for row in summary],
                            "oblique_difference_over_gap_before_after":[tidy(old),tidy(new)],
                            "pair_record_probability":tidy(rates[1:].sum()),
                            "both_successor_records_positive_per_original_cycle":tidy(rates[1:]@feedback),
                            "competing_capture_with_same_recorded_energy_and_rest_mass":competitors}
    nonzero_signal=abs(outcomes["1"]["oblique_difference_over_gap_before_after"][1])
    margin=(nonzero_signal-2*retained*CFG["before_direction_read_absolute_budget"]
            -4*CFG["after_direction_read_absolute_budget"])
    assert margin>0
    return {"receiver_mass":bare,"incident_energy_per_end":tidy(omega),"excited_rest_mass":tidy(invariant),
            "rest_frequency_increment":tidy(delta),"kinetic_gain_per_end":tidy(kinetic),
            "postcapture_speed":tidy(p/e),"pressure_retained":tidy(retained),
            "incoming_direction_absolute_budget":CFG["before_direction_read_absolute_budget"],
            "outgoing_direction_absolute_budget":CFG["after_direction_read_absolute_budget"],
            "minimum_closed_prediction_vs_stationary_gap_with_input_and_readout_boxes":
                tidy(margin),
            "rows":outcomes,"open_resonance":[open_resonance(b) for b in CFG["open_resonance_delay_over_loading_examples"]]}


if __name__=="__main__":
    op=argparse.ArgumentParser(description=__doc__)
    op.add_argument("--check",action="store_true")
    args=op.parse_args()
    result=run()
    if args.check:
        if result!=json.loads(OUT.read_bytes()):
            raise ValueError("Round 1845 stored results differ")
        print("1845 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
