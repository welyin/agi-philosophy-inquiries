"""An unknown four-leaf parity routes an actual finite source to one free absorber."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(x,y):
    np.testing.assert_allclose(x,y,atol=3e-11,rtol=0)


def rounded(x):
    value=round(float(x),10)
    return value if value else 0.


def source_probs():
    old=runpy.run_path(str(HERE/CFG["four_leaf_source"]))
    enc=old["CODE"]
    a,b,_=enc.T
    addresses=tuple(k-1 for k in CFG["analyzer_swap"])
    swap=old["swap_matrix"](*addresses)
    close(swap@a,b)
    theta=np.pi*float(Fraction(CFG["analyzer_angle_over_pi"]))
    analyze=np.cos(theta)*np.eye(16)-1j*np.sin(theta)*swap
    plus=(a+1j*b)/np.sqrt(2)
    minus=(a-1j*b)/np.sqrt(2)
    for pair in itertools.combinations(range(4),2):
        split=old["split"](pair)
        weights=[enc.T@vec for vec in (plus,minus)]
        marginals=[old["marginal"](split,np.outer(w,w.conj())) for w in weights]
        close(*marginals)
    bell=np.eye(2)/np.sqrt(2)
    eye=np.eye(16)
    masks={}
    for u,v in itertools.product(range(2),repeat=2):
        diagonal=[]
        for n in range(16):
            s1,s2=(n>>3)&1,(n>>2)&1
            diagonal.append(bell[u^s1,v^s2])
        masks[u,v]=np.diag(diagonal)
    close(sum(k.conj().T@k for k in masks.values()),eye)
    for u in (0,1):
        close(sum(masks[u,v]**2 for v in (0,1)),eye/2)
        close(sum(masks[v,u]**2 for v in (0,1)),eye/2)
    even=sum(masks[u,u]**2 for u in (0,1))
    close(enc.T@even@enc,np.diag([1.,0.,0.]))
    weights={}
    for name,vec in zip(("A","B","plus_i","minus_i"),(a,b,plus,minus)):
        out=analyze@vec
        weights[name]=np.vdot(out,even@out).real
        rho=np.outer(vec,vec.conj())
        other=eye-even
        tagged=even@rho@even+other@rho@other
        close(np.diag(tagged),np.diag(rho))
        if name in ("A","B"):
            close(tagged,rho)
        else:
            close(tagged,(np.outer(a,a)+np.outer(b,b))/2)
            close(np.trace(even@analyze@tagged@analyze.conj().T),.5)
    close(list(weights.values()),[(2+np.sqrt(3))/4,(2-np.sqrt(3))/4,.75,.25])
    return weights


def physical_source():
    old=runpy.run_path(str(HERE/CFG["pair_protocol"]))
    paircfg=json.loads((HERE/CFG["pair_inputs"]).read_bytes())
    raw=old["records_from_original_pair"]()[CFG["source_lambda"]]
    frozen=json.loads((HERE/CFG["pair_results"]).read_bytes())
    np.testing.assert_allclose(raw,frozen["rows"]["0"]["boundary_four_six_by_both_no_record_x_y"],
                               rtol=0,atol=6e-11)
    none,xpair,ypair=raw.sum(axis=0)
    close([none,xpair,ypair],[5/9,2/9,2/9])
    mass,momentum=paircfg["old_mass_and_abs_momentum"]
    omega=math.hypot(mass,momentum)
    bare=paircfg["receiver_rest_mass"]
    old["local_gate"](bare,omega,momentum,np.array([[1.,0,0],[-1.,0,0]]))
    total=bare+omega
    captured=math.sqrt(total**2-momentum**2)
    v=momentum/total
    distance=CFG["clock_units"]["free_flight_after_capture"]*v
    close(captured-bare+total-captured,omega)
    for sign in (-1,1):
        receiver=np.array([total,sign*momentum])
        exterior=np.array([omega,-sign*momentum])
        close(receiver+exterior,[bare+2*omega,0])
        close(receiver[0]**2-receiver[1]**2,captured**2)
    close(2*omega*(xpair+ypair),xpair*omega+(xpair+2*ypair)*omega)
    return xpair,omega,captured,v,distance,bare,momentum


def calculate():
    weights=source_probs()
    hit,omega,excited,v,step,bare,momentum=physical_source()
    frame=CFG["clock_units"]
    assert frame["release_time"]>frame["holder_distance"]+frame["source_distance"]
    hit_time=frame["release_time"]+frame["source_distance"]*omega/momentum
    rows={}
    for name,pr in weights.items():
        bins=np.array([hit*pr,hit*(1-pr),1-hit])
        rows[name]={"even":rounded(pr),"positive_negative_zero_position_law":
                    [rounded(x) for x in bins],"mean_displacement":rounded(step*(bins[0]-bins[1]))}
    transfer={}
    for name,sgn in (("plus_i",1),("minus_i",-1)):
        a=.5+sgn/(2*math.sqrt(3))
        b=1-a
        transfer[name]=[rounded(a),rounded(b)]
        close(a*weights["A"]+b*weights["B"],weights[name])
        # Verify the same transfer for arbitrary calibrated output bins,
        # allowing missed receptions and branch-dependent efficiencies.
        kernels=np.array([[.05,.60,.25,.10],[.18,.15,.22,.45]])
        def response(w):
            return np.array([w,1-w])@kernels
        close(response(weights[name]),a*response(weights["A"])+b*response(weights["B"]))
    return {"round":2054,"vacuum_xpair_ypair":[rounded(5/9),rounded(hit),rounded(2/9)],
            "receiver_mass_if_hit":rounded(excited),"mean_received_energy_all_trials":rounded(hit*omega),
            "mean_rest_gain_all_trials":rounded(hit*(excited-bare)),
            "mean_kinetic_energy_all_trials":rounded(hit*(bare+omega-excited)),
            "mean_source_energy_spent":rounded(2*omega*4/9),
            "mean_other_port_energy":rounded(omega*2/3),
            "time_hit":rounded(hit_time),"time_position":rounded(hit_time+frame["free_flight_after_capture"]),
            "speed_if_hit":rounded(v),"absolute_displacement_if_hit":rounded(step),
            "rows":rows,"unseen_distribution_weights_of_train_A_B":transfer,
            "two_unseen_mean_separation":rounded(hit*step),
            "separation_with_two_mean_error_budgets":rounded(hit*step-2*CFG["mean_displacement_error_per_batch_in_L0"]),
            "phase_blind_competitor_unseen_mean":0.0,
            "raw_two_independent_tree_heralds_before_ancillary_gate": "1/8",
            "raw_two_tree_heralds_and_target_hit": "1/36"}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    payload=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes().replace(b"\r\n",b"\n")!=payload:
            raise SystemExit("Stored recoil results differ")
    else:
        path.write_bytes(payload)
    print("2054 verified",hashlib.sha256(payload).hexdigest()[:12])
