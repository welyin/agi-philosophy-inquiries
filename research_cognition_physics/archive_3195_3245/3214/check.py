"""Independent arrow and neutral hopping on each measured physical Y arm, including missed checkpoints."""
import argparse
from fractions import Fraction
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD=runpy.run_path(str(HERE/P["old_arrows"]))
ARMS=OLD["INP"]["hops_of_arrow_units"]
PATHS=P["active_neutral_paths"]
U=P["U_over_Jzz"]
G=P["g_over_Jzz"]
T=P["t_over_Jzz"]
OCC=list(combinations(sorted(set(sum(PATHS,[]))),2))
REF=OLD["START"]
ANC=P["other_neutral_endpoints_frozen"]
SPECTATOR=OLD["arrow_mask"](OLD["INP"]["unknown_old_spectator"])
COMMON_VERTICES=[1,36,7,49,28,58,23,38]
EDGE_INDEX={frozenset(e):i for i,e in enumerate(OLD["EDGES"])}
COMMON_EDGES=[EDGE_INDEX[frozenset([a,b])] for a,b in zip(COMMON_VERTICES,COMMON_VERTICES[1:]+COMMON_VERTICES[:1])]
assert [REF>>e&1 for e in COMMON_EDGES] in ([0,1]*4,[1,0]*4)
COMMON_SPECTATOR=sum(1<<e for e in COMMON_EDGES)


def arrow_slice(w,arm):
    L=len(arm)
    states=[OLD["swap"](w,[e for i,e in enumerate(arm) if k>>i&1]) for k in range(1<<L)]
    assert None not in states and len(set(states))==len(states)
    allq=np.array([OLD["charge"](s) for s in states])
    masks=[COMMON_SPECTATOR]
    if arm in ARMS:
        masks.append(SPECTATOR)
    for witness in masks:
        assert all(np.array_equal(OLD["charge"](s^witness),q) for s,q in zip(states,allq))
        assert all(all(not witness&(1<<e) for e in move) for move in arm)
    assert np.all(allq[:,ANC[0]]==-2) and np.all(allq[:,ANC[1]]!=-2)
    return states,allq,np.sum(allq**2,axis=1)//2-OLD["bare_energy"](REF)


def arm_prediction(w,arm,path):
    states,q,old=arrow_slice(w,arm)
    L=len(arm)
    d=old[:,None]+U*(1-(q[:,path]==-2).astype(int))
    floor=np.argwhere(d==0).tolist()
    assert floor==[[0,0],[len(states)-1,2]] and min(d[d!=0])>=1
    allowed_saturated=set(np.where(q[0]==-2)[0])|{path[-1]}
    assert all(set(np.where(row==-2)[0])<=allowed_saturated for row in q)
    # Persistent end-to-end symmetry of the full local Hamiltonian, not just its two endpoint energies.
    reflection=None
    for perm in permutations(range(L)):
        refl=[((1<<L)-1)^sum(((k>>r)&1)<<s for r,s in enumerate(perm)) for k in range(1<<L)]
        if np.array_equal(d,np.asarray(d)[refl,::-1]):
            reflection=list(perm)
            break
    assert reflection is not None
    coeff=Fraction(0)
    count=0
    for seq in permutations(range(L+2)):
        if seq.index(L)>seq.index(L+1):
            continue
        k=p=0
        denom=1
        for op in seq[:-1]:
            if op<L:
                k^=1<<op
            else:
                p+=1
            denom*=int(d[k,p])
        assert denom>0
        coeff+=Fraction(1,denom)
        count+=1
    duration=math.pi/(2*float(coeff)*G**L*T**2)
    return duration,{"dimension_when_one_neutral_can_move":len(states)*3,"least_virtual_gap_Jzz":int(min(d[d!=0])),
                     "unperturbed_ground_multiplicity":len(floor),"reflection_bit_permutation":reflection,
                     "first_joint_order":L+2,"paths":count,"absolute_path_coefficient":str(coeff),
                     "predicted_time":round(duration,5)}


def endpoint_kernel(w,arm,path,duration,fermionic):
    states,q,d=arrow_slice(w,arm)
    L=len(arm)
    transfer=np.zeros((len(OCC),len(OCC)),complex)
    error=0
    for frozen in {frozenset(set(z)-set(path)) for z in OCC}:
        ids=[j for j,z in enumerate(OCC) if set(z)-set(path)==frozen]
        size=len(ids)
        h=np.zeros((len(states)*size,)*2)
        for k in range(len(states)):
            for a,i in enumerate(ids):
                z=OCC[i]
                m=k*size+a
                h[m,m]=d[k]+U*(2-sum(int(q[k,v]==-2) for v in z))
                for b in range(L):
                    h[m,(k^(1<<b))*size+a]=G
                for src,dst in zip(path,path[1:]):
                    if (src in z)==(dst in z):
                        continue
                    zz=tuple(sorted(set(z)^{src,dst}))
                    j=ids.index(OCC.index(zz))
                    winding=(-1)**sum(min(src,dst)<v<max(src,dst) for v in z) if fermionic else 1
                    h[m,k*size+j]=T*winding
        assert np.array_equal(h,h.T)
        lam,basis=np.linalg.eigh(h)
        # A posteriori scale of eigensolver residual incl. loss of orthonormality; measured in double precision.
        residual=np.linalg.norm(h-(basis*lam)@basis.T)
        orth=np.linalg.norm(basis.T@basis-np.eye(len(h)))
        bound=(residual+3*max(abs(lam))*orth)*duration+3*orth
        error=max(error,float(bound))
        transfer[np.ix_(ids,ids)]=(basis[-size:]*np.exp(-1j*lam*duration))@basis[:size].T
    return transfer,states[-1],error


def run_histories(times,fermi):
    initial=tuple(P["initial_mobile_fermions"])
    final=(16,21)
    result=[]
    full_amps=[]
    projected_amps=[]
    max_error=0
    for order in [[0,1,2],[2,1,0]]:
        v=np.eye(len(OCC),dtype=complex)[:,OCC.index(initial)]
        projection=1+0j
        current=initial
        s=REF
        segment_probs=[]
        err=0
        for j in order:
            path=PATHS[j]
            transfer,s,resid=endpoint_kernel(s,ARMS[j],path,times[j],fermi)
            beginning=OCC.index(current)
            current=tuple(sorted(set(current)^{path[0],path[2]}))
            de=OCC.index(current)
            amplitude=transfer[de,beginning]
            v=transfer@v
            projection*=amplitude
            segment_probs.append(round(float(abs(amplitude)**2),6))
            err+=resid
        assert current==final
        out=v[OCC.index(final)]
        result.append({"order":order,"conditional_each_window_probabilities":segment_probs,
                       "without_midpoint_checks_branch_success":round(float(abs(out)**2),6)})
        full_amps.append(out)
        projected_amps.append(projection)
        max_error=max(max_error,err)
    def ports(v):
        a,b=v
        bright=abs((a+b)/2)**2
        dark=abs((a-b)/2)**2
        # Report analytic zero below attainable eigensolver precision for this long-time per-arm comparison separately.
        return {"plus":0 if bright<1e-15 else float(f"{bright:.5g}"),
                "minus":0 if dark<1e-15 else float(f"{dark:.5g}")}
    return {"histories":result,"only_final_joint_event":ports(full_amps),
            "all_three_joint_events":ports(projected_amps)},max_error


def compute():
    witnesses=[]
    for j,arm in enumerate(ARMS):
        other=set(e for k,arm0 in enumerate(ARMS) if j!=k for pair in arm0 for e in pair)
        unique=[next(e for e in pair if e not in other) for pair in arm]
        assert len(unique)==len(set(unique)) and len({e for pair in arm for e in pair})==2*len(arm)
        witnesses.append(unique)
    s=REF
    rows=[];times=[]
    for arm,path in zip(ARMS,PATHS):
        tt,row=arm_prediction(s,arm,path)
        rows.append(row);times.append(tt)
        s=OLD["swap"](s,arm)
    r=REF
    for j in [2,1,0]:
        tt,_=arm_prediction(r,ARMS[j],PATHS[j])
        assert tt==times[j]
        r=OLD["swap"](r,ARMS[j])
    assert s==r
    tagged,err=run_histories(times,True)
    untagged,err_b=run_histories(times,False)
    assert max(err,err_b)<0.00002
    single,short=arm_prediction(REF,OLD["INP"]["short_core_transfer_3_to_24"],P["heldout_neutral_path"])
    old=json.loads((HERE/P["single_core_holdout"]).read_text(encoding="utf-8"))
    checked=next(r for r in old["rows"] if r["U_over_Jzz"]==U)
    assert abs(single-checked["predicted_T_hbar_over_Jzz"])<.001
    assert short["absolute_path_coefficient"]==checked["dimensionless_path_sum"] and checked["t_over_Jzz"]==T and checked["g_over_Jzz"]==G
    short_states,short_q,short_d=arrow_slice(REF,OLD["INP"]["short_core_transfer_3_to_24"])
    short_path=P["heldout_neutral_path"]
    assert all(np.all(short_q[:,v]==-2) for v in (6,34))
    hh=np.diag((short_d[:,None]+U*(1-(short_q[:,short_path]==-2).astype(int))).ravel().astype(float))
    for k in range(len(short_states)):
        for j in range(3):
            for bit in range(3):
                hh[3*k+j,3*(k^(1<<bit))+j]=G
            if j<2:
                hh[3*k+j,3*k+j+1]=hh[3*k+j+1,3*k+j]=T
    lam,Q=np.linalg.eigh(hh)
    prob24=abs((Q[0]*Q[-1])@np.exp(-1j*lam*single))**2
    assert abs(prob24-checked["unfiltered_joint_delivery_at_predicted_T"])<1e-6
    return {"round":3214,"arm_data":rows,"private_arrow_for_each_primitive":witnesses,
            "old_Y_six_ring_overlap_short_edges":sorted({e for mv in OLD["INP"]["short_core_transfer_3_to_24"] for e in mv if SPECTATOR&(1<<e)}),
            "alternative_common_eight_cycle_edges":[i for i in range(128) if COMMON_SPECTATOR>>i&1],
            "sum_all_arm_times":round(sum(times),4),"fermionic_neutral":tagged,"bosonic_neutral_same_contact":untagged,
            "measured_eigensolver_three_arm_amplitude_scale_below":2e-5,
            "single_core_holdout":{"certified_input_geometry":short,"recomputed_joint_delivery":round(float(prob24),6),
                                   "old_joint_delivery_at_same_time":checked["unfiltered_joint_delivery_at_predicted_T"]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=json.dumps(compute(),ensure_ascii=False,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        assert path.read_text(encoding="utf-8")==output
        print("3214 OK: signed complete two-history transfer, final-only readout, and independent 3-to-24 prediction")
    else:
        path.write_text(output,encoding="utf-8")

