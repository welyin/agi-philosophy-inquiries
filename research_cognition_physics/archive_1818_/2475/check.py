"""Compile the two-source router and exercise the original reversible fusion matrix."""
import argparse
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def elimination(vector):
    work = vector.copy()
    angles = []
    for j in range(len(vector)-1, 0, -1):
        a,b = work[j-1:j+1]
        angle = math.atan2(-b,a) if (a or b) else 0.
        angles.append((j,angle))
        work[j-1:j+1] = (math.hypot(a,b),0)
    return angles


def matrix(angles, n):
    out = np.eye(n)
    for j,theta in angles:
        c,s = math.cos(theta),math.sin(theta)
        out[j-1:j+1] = np.array([[c,-s],[s,c]]) @ out[j-1:j+1]
    return out


def compile_pair(p0,p1):
    u,v = np.sqrt(p0),np.sqrt(p1)
    np.testing.assert_allclose([u@u,v@v],1)
    n=len(u)
    prep=elimination(u)
    np.testing.assert_allclose(matrix(prep,n).T[:,0],u,atol=3e-14)
    if np.array_equal(u,v):
        return u,v,prep,[],np.eye(n),np.eye(n)
    w = (u-v)/np.linalg.norm(u-v)
    align=elimination(w)
    j,angle=align[-1]
    align[-1]=(j,angle-math.pi/4)
    bmat=matrix(align,n)
    odd=(np.eye(n)[:,0]-np.eye(n)[:,1])/math.sqrt(2)
    np.testing.assert_allclose(bmat@w,odd,atol=3e-14)
    swap=np.eye(n)
    swap[[0,1]]=swap[[1,0]]
    reflect=bmat.T@swap@bmat
    np.testing.assert_allclose(reflect@u,v,atol=4e-13)
    np.testing.assert_allclose(2*(odd@bmat@u)**2,1-u@v,atol=1e-14)
    return u,v,prep,align,bmat,reflect


def original_material(old, reflect, u, v, energy_gap):
    # Attach a two-level bank only to the actual parent/active-child block of ROUTER.
    orig=old["original"]
    gates=(orig.V,orig.ROUTER,orig.ACTIVE_UPDATE,orig.ACTIVE_B_ROUTER,orig.Z_RETURN)
    assert all(np.isreal(g).all() for g in gates)
    router=orig.ROUTER
    indices=np.r_[2*np.arange(16)+1,2*np.arange(16,32)]
    closed=np.eye(64)
    closed[np.ix_(indices,indices)]=router
    np.testing.assert_allclose(closed.T@closed,np.eye(64),atol=2e-14)
    assert energy_gap == 5
    # Coalesced flag f=0 contains the temporarily credited bank unit.
    record=indices[:16]
    yplus=np.array([1,1j])/math.sqrt(2)
    def initial(label,anchor):
        z=np.kron([0,1],np.kron(orig.READY@label,orig.READY@anchor))
        return np.kron(z,[1,0])
    def copy_flag(state):
        # Matter+bank, neutral control, route. No measured flag.
        shape=state.shape
        fused=(closed@state.reshape(64,-1)).reshape(shape)
        fused[record]=fused[record][:,::-1,:]
        return (closed@fused.reshape(64,-1)).reshape(shape)
    merge=[]
    res=[]
    for label in [yplus,yplus.conj()]:
        row=[]
        for anchor in [yplus,yplus.conj()]:
            legs=closed@initial(label,anchor)
            row.append(round(float(np.linalg.norm(legs[record])**2),8))
        merge.append(row)
        z=initial(label,yplus)
        state=np.einsum('a,b,c->abc',z,[1,0],u)
        tagged=copy_flag(state)
        tagged[:,1,:]=tagged[:,1,:]@reflect.T
        final=copy_flag(tagged)
        expected=np.einsum('a,b,c->abc',z,[1,0],u if len(merge)==1 else v)
        np.testing.assert_allclose(final,expected,atol=1e-13)
        res.append(np.linalg.norm(final-expected))
    assert merge == [[0.,1.],[1.,0.]]
    return merge, max(res)


def run():
    cfg=read(HERE/'inputs.json')
    old=runpy.run_path(str(HERE.parent/'2472/check.py'))
    clock,amps=old["ready_pair"]()
    settings=read(HERE/cfg["settings"])
    calibration=read(HERE/cfg["open_calibration"])
    qr=calibration["moments"]["energy+F90+time"]["whitened_qr_backgrounds_signal_and_candidates"]
    L,eta=settings["opportunities"],settings["branch_contrast"]
    _,_,beta=old["paid_projection"](qr,calibration["template_totals"],L)
    temp=old["time_templates"]()
    active=temp.sum(axis=1)
    center=np.r_[active,L-sum(active)]
    change=temp[:,0]-temp[:,1:]@beta
    direction=np.r_[change,-sum(change)]
    p0,p1=(center+eta*direction)/L,(center-eta*direction)/L
    u,v,prep,align,_,reflection=compile_pair(p0,p1)
    # Cases with coincident branches, a zero, disjoint support, and dimension one.
    for a,b in [([1,0],[0,1]),([1,0,0],[0,.4,.6]),([0,1,0],[0,1,0]),([1],[1])]:
        compile_pair(a,b)
    gap=2*cfg['store_energies_N_C'][1]-cfg['store_energies_N_C'][0]
    merge,col_error=original_material(old,reflection,u,v,gap)
    assert col_error < 1e-12
    np.testing.assert_allclose(amps,np.eye(2)/math.sqrt(2),atol=2e-14)
    per=float(u@v)
    visibility=per**L
    fine=read(HERE/cfg["fine_result"])["direct_fine_readout"]
    def expected_odd(batch):
        return -L*math.expm1(math.log(batch)/L)/2
    rounded=lambda x:np.round(x,11).tolist()
    return {"round":2475,"first_seed_tick":clock,"slots":L,
            "p0_ten_times_then_return":rounded(p0),"p1_ten_times_then_return":rounded(p1),
            "inverse_prep_elimination_rad_descending_adjacent_pairs":rounded([a for _,a in prep]),
            "basis_before_fixed_swap_rad_descending_adjacent_pairs":rounded([a for _,a in align]),
            "marker_one_per_branch":True,"ordinary_two_rail_rotations_per_slot":len(prep)+2*len(align),
            "controlled_swaps_per_slot":1,"sign_to_neutral_writes_if_reused_per_batch":2,
            "reversible_birth_contacts_for_two_neutral_writes":4,
            "opposite_sign_fusion_probability_rows_label_cols_anchor":merge,
            "fusion_branch_temp_credit_units":gap,"common_rail_history_visibility":round(visibility,9),
            "original_Bell_return_after_irreversible_release":round((1+visibility)/2,9),
            "one_slot_visibility":round(per,12),"all_slot_odd_checks_mean_time_rail":round(expected_odd(visibility),9),
            "all_slot_odd_checks_mean_full_fine_rail":round(expected_odd(fine),9),
            "per_primitive_error_sufficient_for_assumed_aggregate_budget":
                float(f'{cfg["example_aggregate_trace_budget"]/(31*L+6):.10g}')}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    calculated=run()
    payload=(json.dumps(calculated,indent=2)+'\n').encode()
    out=HERE/'results.json'
    if parser.parse_args().check:
        assert read(out)==calculated
    else:
        out.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
