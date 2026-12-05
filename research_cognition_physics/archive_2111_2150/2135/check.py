"""Two deliverable receipts, energy modes of the stars and physical inverse birth."""
import argparse
import hashlib
import importlib.util
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("actual_star", HERE / DATA["same_star_script"])
star = importlib.util.module_from_spec(spec)
spec.loader.exec_module(star)


def number(x):
    return round(float(x), 10) or 0.0


def embed_on_leaf(i, j, block):
    u = np.eye(4, dtype=complex)
    u[np.ix_([i,j],[i,j])] = block
    return u


def leaf_fourier():
    """Reduce the desired 3x3 to diagonal; synthesize each mixing via the same hub."""
    f = np.exp(2j*pi*np.outer(np.arange(3),np.arange(3))/3)/sqrt(3)
    remaining = f.copy()
    eliminators = []
    for col, i, j in [(0,1,2),(0,0,1),(1,1,2)]:
        a,b = remaining[i,col],remaining[j,col]
        r = np.hypot(abs(a),abs(b))
        if abs(b) < 1e-14:
            continue
        phase = (a/abs(a) if abs(a) else 1) * np.conj(b/abs(b))
        c,s = abs(a)/r, abs(b)/r
        target = embed_on_leaf(i,j,np.array([[c,s*phase],[-s*np.conj(phase),c]]))
        # Swapping leaf i into hub converts its resonant hub-j pulse to a real rotation.
        route = star.pulse(star.SITE[i],star.HUB,pi/2)
        intrinsic = route.conj().T @ star.pulse(star.HUB,star.SITE[j],np.arctan2(s,c)) @ route
        shift = np.eye(4,dtype=complex)
        shift[i,i] = phase
        made = shift @ intrinsic @ shift.conj().T
        star.assert_equal(target,made)
        remaining = made[:3,:3] @ remaining
        eliminators.append(made)
    star.assert_equal(remaining,np.diag(np.diag(remaining)))
    assembled = np.diag(np.append(np.diag(remaining),1))
    for rotation in reversed(eliminators):
        assembled = rotation.conj().T @ assembled
    star.assert_equal(assembled[:3,:3],f)
    return assembled


def root_and_link():
    # Occupied basis is (charge sign bit a, sign bit b, neutral bit m).
    sort = np.zeros((8,8),dtype=complex)
    birth = np.zeros((8,2),dtype=complex)
    for a in range(2):
        birth[4*a+2*(1-a),a]=1
        for b in range(2):
            for m in range(2):
                m1=m^a
                aa,bb=(b,a) if m1 else (a,b)
                sort[4*aa+2*bb+m1,4*a+2*b+m]=(-1)**m1
    ordered=sort@birth
    star.assert_equal(ordered.conj().T@ordered,np.eye(2))
    star.assert_equal(np.nonzero(np.sum(abs(ordered),axis=1))[0],[2,3])
    rebuilt=birth.conj().T@sort.conj().T@ordered
    star.assert_equal(rebuilt,np.eye(2))
    mark=np.eye(8)
    mark[3,3]=-1
    rival=birth.conj().T@sort.conj().T@mark@ordered
    star.assert_equal(rival,np.diag([1,-1]))
    scans=[]
    for page in [0,1]:
        lo=[-1,-1,-1]
        high=[-1,-1,-1]
        lo[page]=1
        flux=DATA["initial_lane_flux"]
        j=DATA["initial_lane_battery_level"]
        for i in range(3):
            nf=flux+lo[i]-high[i]
            cost=(lo[i]-high[i])/2+(nf**2-flux**2)/4
            j-=cost
            assert 0<=j<=DATA["lane_battery_capacity"]
            lo[i],high[i]=high[i],lo[i]
            flux=nf
        assert flux==2 and j==0 and high[page]==1 and sum(lo)==-3
        scans.append([flux,int(j),high.index(1)])
    return rebuilt, {"one_lane_final_flux_level_decoded_bit":scans,
            "both_lanes_total_work_out_in_w":4,
            "root_Bell_fidelity_ideal":number(abs(np.trace(rebuilt)/2)**2),
            "root_Bell_fidelity_hidden_pi_phase":number(abs(np.trace(rival)/2)**2)}


def full_stars():
    cfg=json.loads((HERE/DATA["star_input"]).read_text(encoding="utf-8"))
    det=cfg["hub_detuning_over_K"]
    t=sqrt(cfg["squared_real_hopping_over_K_squared"])
    omega=sqrt(det**2+12*t*t)
    gap=(omega-det)/2
    theta=np.arcsin(sqrt(gap/omega))
    w=star.hub_phase(-pi/2)@star.pulse(star.S,star.HUB,theta)@star.hub_phase(pi/2)
    modes=w@leaf_fourier()
    h=det*star.outer(star.HUB,star.HUB)+sqrt(3)*t*(star.outer(star.HUB,star.S)+star.outer(star.S,star.HUB))
    star.assert_equal(modes.conj().T@h@modes,np.diag([-gap,0,0,det+gap]))
    base,_=star.pair_page()
    dress=np.kron(np.kron(w,w),np.eye(2))
    analyse=np.kron(np.kron(modes.conj().T,modes.conj().T),np.eye(2))
    return modes,dress,analyse,base,gap


def page_effect(phase,modes,dress,analyse,base):
    # Relative phase realized by the same conditional double-hub dwell/unroute.
    diag=np.eye(16,dtype=complex)
    for a in range(3):
        for b in range(3):
            if (a-b)%3==2:
                diag[4*a+b,4*a+b]=np.exp(1j*phase)
    u=analyse@dress@np.kron(diag,np.eye(2))@base@dress.conj().T
    return u@np.kron(np.kron(modes,modes),np.array([[1],[0]]))


def distribution(effect,k,l):
    # Both stations receive copies of the same bit. Certificate retains the finer two mode labels.
    tensor=effect[:,4*k+l].reshape(4,4,2)
    p=np.abs(tensor)**2
    star.assert_equal(p.sum(),1)
    result=np.empty((2,3))
    for q in range(3):
        result[:,q]=p[(k+q)%3,(l-q)%3]
    star.assert_equal(result.sum(),1)
    return result


def run():
    modes,dress,analyse,base,gap=full_stars()
    k,l=DATA["incoming_quasimomenta_mod_3"]
    results={}
    old=json.loads((HERE/DATA["star_result"]).read_text(encoding="utf-8"))
    initial,capacity=DATA["star_scale_battery_initial_and_capacity_in_delta"]
    for n in [-2,-1,0]:
        assert 0<=initial-n<=capacity
        assert initial-n+n==initial
    rebuilt,delivery=root_and_link()
    for phase_units in DATA["additional_phases_at_relative_leaf_2_over_pi"]:
        phase=pi*phase_units
        effect=page_effect(phase,modes,dress,analyse,base)
        p=distribution(effect,k,l)
        bell=np.eye(2).reshape(4)/sqrt(2)
        closure=np.zeros((2,2),dtype=complex)
        for q in range(3):
            a,c=(k+q)%3,(l-q)%3
            routed=[]
            for site in (a,c):
                routed.append(star.pulse(star.SITE[site],star.HUB,pi/2)@star.SITE[site])
            both_home=np.vdot(np.kron(star.HUB,star.HUB),np.kron(*routed))
            for b in range(2):
                amplitude=effect[(4*a+c)*2+b,4*k+l]*both_home
                assert delivery["one_lane_final_flux_level_decoded_bit"][b][2]==b
                kraus=amplitude*rebuilt
                closure+=kraus.conj().T@kraus
                with_partner=np.kron(kraus,np.eye(2))@bell
                star.assert_equal(abs(np.vdot(bell,with_partner))**2,p[b,q])
        star.assert_equal(closure,np.eye(2))
        for b in [0,1]:
            sign=1 if b==0 else -1
            expected=[1/6+sqrt(2)*np.cos(phase+sign*2*pi*q/3)/9 for q in range(3)]
            star.assert_equal(p[b],expected)
            # Holds for the entire incoming low two-star space, not just (1,0).
            both_dark_rows=[(4*a+c)*2+b for a in (1,2) for c in (1,2)]
            incoming=[4*a+c for a in range(3) for c in range(3)]
            assert np.linalg.matrix_rank(effect[np.ix_(both_dark_rows,incoming)])==4
        for a in range(3):
            ret=star.pulse(star.SITE[a],star.HUB,pi/2)@star.SITE[a]
            star.assert_equal(ret,-1j*star.HUB)
        means=[]
        for s in range(3):
            weights=[]
            change=[]
            for i in range(3):
                j=(s-i)%3
                prob=distribution(effect,i,j).sum(axis=0)
                energy=lambda a,b:-gap*(int(a==0)+int(b==0))
                e=energy(i,j)
                changes=[energy((i+q)%3,(j-q)%3)-e for q in range(3)]
                weights.append(np.exp(-e/24))
                change.append(prob@changes)
            means.append(np.average(change,weights=weights))
        if phase_units==0:
            assert list(map(number,means)) == old["dressed_pair"]["energy_change_over_K_per_accepted_sector"]
        results[str(phase_units)]={"both_equal_pages_by_q":[list(map(number,row)) for row in p],
                                   "mean_write_energy_over_K":number(gap*p[:,1].sum()),
                                   "thermal_mean_by_sector_over_K":list(map(number,means))}
    positive=np.array(results["0.5"]["both_equal_pages_by_q"])
    negative=np.array(results["-0.5"]["both_equal_pages_by_q"])
    star.assert_equal(positive.sum(axis=0),negative.sum(axis=0))
    star.assert_equal(positive.sum(axis=1),negative.sum(axis=1))
    return {"q_order":[0,1,2],"two_delivered_page_rows":["00","11"],
            "conditional_on_ready_root_inclusive_results":results,
            "page00_both_dark_abs_difference":number(sqrt(6)/9),
            "return_storage_min_dimension_on_both_dark_general_input":4,
            "physical_root_return_and_delivery":delivery}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    raw=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    out=HERE/"results.json"
    if verify:
        if out.read_bytes()!=raw:
            raise ValueError("star receipts, homecoming, modes or physical link changed")
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
