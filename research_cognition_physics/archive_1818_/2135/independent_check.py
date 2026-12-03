"""Actual two-gear readout followed by two alternative neutral-memory couplings."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def pair_amplitudes():
    # Leaf basis of the actual decoded 2134 material. The two orthogonal
    # outputs r abbreviate the physically copied registers |00>, |11>.
    angle=[0.,math.pi/2,math.pi/4]
    page=np.array([[math.cos(x),math.sin(x)] for x in angle])
    f=np.exp(2j*math.pi*np.outer(np.arange(3),np.arange(3))/3)/math.sqrt(3)
    seed=np.outer(f[:,1],f[:,0])
    joint=[]
    for r in range(2):
        written=seed*np.array([[page[(a-b)%3,r] for b in range(3)] for a in range(3)])
        joint.append(f.conj().T @ written @ f.conj())
    weights=np.zeros((2,3))
    for r in range(2):
        for q in range(3):
            weights[r,q]=abs(joint[r][(1+q)%3,(-q)%3])**2
    assert abs(weights.sum()-1)<1e-12
    return weights


def results():
    weights=pair_amplitudes()
    a=(1.5+math.sqrt(2))/9
    b=(1.5-1/math.sqrt(2))/9
    assert np.allclose(weights,[[a,b,b],[a,b,b]],atol=1e-14)
    ident=np.eye(2)
    zgate=np.diag([1.,-1.])
    bell=np.array([1.,0,0,1.])/math.sqrt(2)
    bell1=np.kron(zgate,ident) @ bell
    bell_states=[np.outer(v,v) for v in [bell,bell1]]
    copy=np.zeros((8,4))
    # True amount/orientation label is a qubit with an untouched external
    # qubit. Copy it into a new private neutral slot, never copy that partner.
    for memory in range(2):
        for partner in range(2):
            copy[4*memory+2*partner+memory,2*memory+partner]=1
    assert np.allclose(copy.T @ copy,np.eye(4))
    split=(copy@bell).reshape(4,2)
    d_choi=split@split.T
    assert np.allclose(d_choi,(bell_states[0]+bell_states[1])/2)
    for bit in [0,1]:
        xket=np.array([1,(-1)**bit])/math.sqrt(2)
        restored=np.kron(zgate if bit else ident,ident) @ (split@xket)
        assert np.allclose(restored,bell/math.sqrt(2))
    # QND flags for each true endpoint's dark/bright energy, in units mu.
    local_energies=[(1,0),(1,1),(0,1)]
    good=np.zeros((2,3,2))
    damaged=np.zeros_like(good)
    choi_good=np.empty((2,3,4,4))
    choi_damaged=np.empty_like(choi_good)
    for r in range(2):
        for q in range(3):
            flip=int(q!=0 and (r ^ int(q==2)))
            prob=weights[r,q]
            good[r,q,flip]=prob
            damaged[r,q]=prob*np.array([1.,0.] if q==0 else [.5,.5])
            choi_good[r,q]=prob*bell_states[flip]
            choi_damaged[r,q]=prob*(bell_states[0] if q==0 else d_choi)
    assert np.allclose(good.sum(axis=2),damaged.sum(axis=2))
    assert np.allclose(choi_good.sum(axis=0),choi_damaged.sum(axis=0))
    assert np.allclose(choi_good.sum(axis=1),choi_damaged.sum(axis=1))

    def best(table,available):
        bins={}
        for r in range(2):
            for q in range(3):
                labels={"r":r,"q":q,"sum":sum(local_energies[q])}
                key=tuple(labels[name] for name in available)
                bins[key]=bins.get(key,np.zeros(2))+table[r,q]
        return float(sum(max(masses) for masses in bins.values()))
    access={"no_page":(),"two_copied_pages_only":("r",),"two_station_energies_only":("q",),
            "pages_and_sum_of_energies":("r","sum"),"pages_and_two_station_energies":("r","q")}
    scores={key:[best(good,columns),best(damaged,columns)] for key,columns in access.items()}
    assert np.allclose(scores["pages_and_two_station_energies"],[1,1-2*b])
    assert np.allclose(scores["pages_and_sum_of_energies"],[1-b,1-2*b])
    ret={"units":"per qualified hit with both original particles loaded and independent ancestor probe ready",
         "momentum_transfer_q_by_column":[0,1,2],"two_station_energy_bins_in_units_3K_over_2":local_energies,
         "distribution_two_pages_and_recoil":np.round(weights,12).tolist(),
         "both_channels_unrepaired_bell_fidelity":round(float(good[:,:,0].sum()),12),
         "P_page0_two_dark_bell_pass_unrepaired":[round(float(x[0,1,0]),12) for x in [good,damaged]],
         "best_bell_fidelity_by_timely_access_good_damaged":{k:[round(y,12) for y in v] for k,v in scores.items()},
         "fraction_needing_one_X_basis_notice_to_recover_damaged":round(4*b,12),
         "maximum_flagged_exact_unknown_return_good_damaged":[1.,round(2*a,12)],
         "optimal_damaged_if_private_X_notice_timely_half_active_trials":round(1-b,12)}
    return ret


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=json.dumps(results(),ensure_ascii=False,indent=2)+"\n"
    fn=HERE/"independent_results.json"
    if args.check:
        if json.loads(fn.read_text(encoding="utf-8"))!=json.loads(raw):
            raise SystemExit("joint return results differ")
    else:
        fn.write_text(raw,encoding="utf-8")
    print("2135 independent",hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
