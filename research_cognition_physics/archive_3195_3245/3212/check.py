"""Joint shadow transport in the exact original Y component (fixed neutral loop sector)."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
M=runpy.run_path(str(HERE/P["bare_program"]))
RAW=json.loads((HERE/P["physical_moves"]).read_text(encoding="utf-8"))
E=M["EDGES"]
CO=M["COORD"]
START=M["START"]
G=RAW["hops_of_arrow_units"]


def odd_delta_rules():
    found=[]
    for f in product([0,1],repeat=5):
        ok=all((f[a]^f[a+1])==(f[b]^f[b+1]) for a in range(4) for b in range(4))
        if ok:
            found.append(list(f))
    return found


def propagate(psi,bonds,weights,diag,time):
    steps=max(1,math.ceil((max(abs(diag))+len(bonds))*time/2))
    dt=time/steps
    for _ in range(steps):
        term=psi.copy()
        out=term.copy()
        for k in range(1,25):
            applied=diag[:,None]*term
            for (r,c),w in zip(bonds,weights):
                applied[r]+=w*term[c]
            term=(-1j*dt/k)*applied
            out+=term
        psi=out
    return psi,steps*math.exp(2)*2**25/math.factorial(25)


def compute():
    typ=tuple(P["selected_B_coordinate_residues_mod_four"])
    selected={b for _,b in E if tuple(x%4 for x in CO[b])==typ}
    special=[e for e,(a,b) in enumerate(E) if b in selected]
    assert len(special)==32 and len(selected)==8 and len({E[i][0] for i in special})==32
    mask=M["arrow_mask"](RAW["unknown_old_spectator"])
    assert not any(mask>>j&1 for j in special)
    s,idx,bonds,qs,d=M["reachable"](G,mask)
    pairs=[p for arm in G for p in arm]
    active={E[e][1] for e,f in pairs if E[e][1] in selected}
    assert len(active)==1
    center=active.pop()
    stars=sorted(a for a,b in E if b==center)
    ed={a:i for i,(a,b) in enumerate(E) if b==center}
    n0=set(P["neutral_occupied_start"])
    def local_occupancies(w):
        return {a for a in stars if not (w>>ed[a]&1)}
    assert local_occupancies(START)==set(stars)&n0
    permutation={}
    coords_to_site={tuple(x):i for i,x in enumerate(CO)}
    for i,x in enumerate(CO):
        permutation[i]=coords_to_site[tuple((z+v)%8 for z,v in zip(x,P["secondary_frame_translation_quarter_a"]))]
    assert {permutation[i] for i in selected}==selected
    def change_sign(occ):
        return (-1)**sum(i<j and permutation[i]>permutation[j] for i in occ for j in occ)
    rephase=np.asarray([change_sign(local_occupancies(w)) for w in s])
    weights=[]
    for (e,f),(rows,cols) in zip(pairs,bonds):
        assert E[e][1]==E[f][1]
        if E[e][1]!=center:
            weights.append(1)
            assert np.all(rephase[rows]==rephase[cols])
            continue
        a,b=sorted([E[e][0],E[f][0]])
        lo,hi=sorted([permutation[a],permutation[b]])
        signs=[]
        others=[]
        for kk in cols:
            nums=local_occupancies(s[kk])
            signs.append((-1)**sum(a<pt<b for pt in nums))
            others.append((-1)**sum(lo<permutation[pt]<hi for pt in nums))
        assert np.all(rephase[rows]*rephase[cols]*signs==others)
        assert all(local_occupancies(s[r])==local_occupancies(s[c])^{a,b} for r,c in zip(rows,cols))
        weights.append(np.array(signs)[:,None])
    histories=[]
    for order in [(0,1,2),(2,1,0)]:
        w=START
        nodes=[]
        for arm in order:
            w=M["swap"](w,G[arm])
            a_cores={i for i,q in enumerate(M["charge"](w)[:32]) if q==-2}
            assert a_cores==local_occupancies(w)
            nodes.append(idx[w])
        histories.append(nodes)
    assert histories[0][-1]==histories[1][-1]
    final=histories[0][-1]
    bare_saved=json.loads((HERE/"../3210/results.json").read_text(encoding="utf-8"))
    readings=[]
    for time in P["holdout_times"]:
        v=np.zeros((len(s),3),complex)
        v[0]=1
        for j in range(3):
            v,err=propagate(v,bonds,weights,d,time)
            if j<2:
                for k in range(2):
                    v[np.arange(len(s))!=histories[k][j],k]=0
                    assert np.sum(np.all(qs==qs[histories[k][j]],axis=1))==1
        a,b,c=v[final]
        plus=abs(a+b)**2/4
        minus=abs(a-b)**2/4
        readings.append({"each_gate_time":time,"prepared_bright":float(f"{plus:.11g}"),"prepared_dark":float(f"{minus:.11g}"),
                         "success_conditioned_bright":float(f"{plus/(minus+plus):.11g}"),
                         "without_filters_final_charge_and_string":float(f"{abs(c)**2:.11g}"),
                         "three_gate_amplitude_truncation_exact_arithmetic":float(f"{3*err*(1+err)**2:.4g}")})
    target=M["swap"](START,RAW["short_core_transfer_3_to_24"])
    assert set(stars)&{i for i,q in enumerate(M["charge"](target)[:32]) if q==-2}=={6}
    n_end=local_occupancies(target)|(n0-set(stars))
    assert n_end=={6,21,34,63} and 24 not in n_end
    one=M["swap"](START,[G[0][0]])
    def saturated(w):
        return {i for i,q in enumerate(M["charge"](w)) if q==-2}
    changed_saturation=saturated(START)^saturated(one)
    assert changed_saturation=={3}
    short_g=RAW["short_core_transfer_3_to_24"]
    assert sum(E[a][1] in selected for a,b in short_g)==1
    short_states=[START]
    for e,f in short_g:
        short_states.extend(w^(1<<e)^(1<<f) for w in list(short_states))
    tagged_bit=next(j for j,(e,f) in enumerate(short_g) if E[e][1] in selected)
    se,sf=short_g[tagged_bit]
    lower,upper=sorted((E[se][0],E[sf][0]))
    short_signs={(-1)**sum(lower<a<upper for a in local_occupancies(w)) for w in short_states}
    assert len(set(short_states))==8 and len(short_signs)==1
    # The only signed coordinate is rephased on its '1' slice, leaving every probability unchanged.
    sign=short_signs.pop()
    gauge=[sign if k&(1<<tagged_bit) else 1 for k in range(8)]
    for k in range(8):
        for j in range(3):
            assert gauge[k]*gauge[k^(1<<j)]==(sign if tagged_bit==j else 1)
    assert P["bare_microscopic_matrix_element_over_Jzz"]==RAW["g"]/RAW["Jzz"]==1
    return {"round":3212,"single_site_parity_rules_in_order_minus2_to_plus2":odd_delta_rules(),
            "sites_with_saturation_changed_by_first_actual_XY":sorted(changed_saturation),
            "marked_B":sorted(selected),"one_specific_real_bond_per_A":special,
            "all_32_holes_if_every_A_registered":sorted(a for e,(a,b) in enumerate(E) if b in selected and not (START>>e&1)),
            "four_neutral_endpoints_for_actual_limited_trial":sorted(n0),"active_center":center,"star_arms":stars,
            "tagged_steps_per_macro_arm":[sum(E[a][1] in selected for a,b in arm) for arm in G],
            "signed_graph_dimension":len(s),"translated_second_Y":[permutation[i] for i in RAW["Y_arm_center_output_arm"]],
            "translated_second_B_center":permutation[center],"canonical_order_translation_gauge_checked_on_all_edges":True,
            "finite_joint_dynamics":readings,"short_transfer_negative_control":{"old_charge_reaches":24,
                "neutral_finishes_at":21,"endpoint_set":sorted(n_end),"joint_success_at_24_in_new_layer":0,
                "bare_charge_probabilities_for_g_.05_and_.1":[x["full_probability_at_predicted_time"] for x in bare_saved["short_step"]["cubic_held_out"]]}}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true");args=ap.parse_args()
    text=json.dumps(compute(),indent=2)+"\n"
    target=HERE/"results.json"
    if args.check:
        assert target.read_text(encoding="utf-8")==text
        print("3212 OK: signed physical core exchange, translated star and failed outside-star holdout")
    else:
        target.write_text(text,encoding="utf-8")

