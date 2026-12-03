"""Undo real position flags before the old thermal echo and test retained public facts."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
OUT = HERE/"results.json"


def same(x,y):
    np.testing.assert_allclose(x,y,atol=2e-9,rtol=0)


def values(x):
    return np.round(np.asarray(x),10).tolist()


def frontier(p):
    return (1-p)/2+math.sqrt(2*p*(1-p))


def best_guess(v):
    return (math.sqrt(1+2*v)+2*math.sqrt(1-v))**2/9


def tags(p,mode):
    # Axes: retained parity (its perfectly copied pages are an isometric code),
    # possibly noisy public trit, retained/private key, and raw trit after inverse.
    data = np.zeros((6,2,3,3,3),complex)
    for j in range(6):
        i = j%3
        if mode=="old":
            data[j,0,0,0,i] = 1
            continue
        h = j%2 if mode!="nothing" else 0
        if mode in ("parity","nothing"):
            data[j,h,0,0,i] = 1
        else:
            for t in range(3):
                amp = math.sqrt(p if t==0 else (1-p)/2)
                data[j,h,(i+t)%3,t if mode=="leaked" else 0,i] = amp
        # The old reversible subtraction takes the control from the physical
        # occupied station, not from a classical copy of its label.
        data[j] = np.roll(data[j],-i,axis=-1)
    same(np.sum(abs(data)**2,axis=(1,2,3,4)),1)
    if mode!="old":
        same(np.sum(abs(data[:,:,:,:,1:])**2),0.)
    return data.reshape(6,-1)


def instrument(table,k,x_read,heat):
    q=[]
    for shift in CFG["translations"]:
        read=[]
        phase = np.exp(1j*shift*math.pi*k/3)
        for site in range(6):
            u, v = table[site], table[(site+shift)%6]*phase
            success, real_part = x_read(u,v)
            same(success,1.)
            same(real_part,np.vdot(u,v).real)
            read.append(heat[0]+(heat[1]-heat[0])*(1-real_part)/2)
        q.append(float(np.mean(read)))
    return np.array(q)


def public_wiring():
    ledger = runpy.run_path(str(HERE/CFG["ledger_loader"]))["load_ledger"]()
    runpy.run_path(str(HERE/CFG["native_trit_reverse"]))["witness_partner"]()
    instances=0
    # Superposed branches that differ by two real sites have identical parity.
    # All copied page histories, grants, faults and return ports are compared.
    for j,left,right in itertools.product(range(6),(0,1),(0,1)):
        h = j%2
        other = (j+2)%6%2
        assert other==h
        for damaged,alternate in zip(ledger["faults"](h,h),ledger["faults"](other,other)):
            fixtures=[]
            for start in (damaged,alternate):
                old, new=ledger["commit"](start,left,right)
                rows = ledger["all_snapshots"](new)
                result=[]
                for end in (0,2):
                    history,action=ledger["read_local"](rows[end])
                    assert history==h and action==h^(left & right)
                    result.append(ledger["probe_outputs"](action,end//2))
                fixtures.append((old, new, result))
            assert fixtures[0]==fixtures[1]
            instances+=1
    return instances


def calculate():
    prior=runpy.run_path(str(HERE/CFG["thermal_read"]))
    prior_output=json.loads((HERE.parent/"1850"/"results.json").read_bytes())
    x_read=runpy.run_path(str(HERE/CFG["echo"]))["x_reader"]()
    heat=prior["material_readout"]()
    fock=runpy.run_path(str(prior["HERE"]/prior["CFG"]["statistics"]))["fock"]
    distributions={"heavy":np.array(fock(True)["identical_pure"]),
                   "light":np.array(fock(False)["identical_pure"])}
    area=json.loads((HERE.parent/"1828"/"results.json").read_bytes())
    area_gain=np.mean(area["per_label_measured_six_area"])-area["old_total_area"]
    table={}
    for mode in ("old","nothing","parity","coherent","leaked"):
        p=CFG["reference_choice"]
        pointers=tags(p,mode)
        meter=np.column_stack([instrument(pointers,k,x_read,heat) for k in range(7)])
        pilot=meter[:,6]
        row={"pilot_heat_by_1_2_3":values(pilot),"pilot_shift_2_area":values(area_gain*pilot[1]),
             "apparent_two_or_four_in_pilot":values((.2+pilot[0]+pilot[1]-pilot[2])/1.05),
             "apparent_nonmultiple_in_pilot":values((.2+pilot[1])/.525)}
        for species,dist in distributions.items():
            qs=meter@dist
            v=(.15-pilot[1])/.35
            row[species]={"three_heats":values(qs),"relative_estimate_nonmultiple":None}
            if v>1e-8:
                inferred=(2/3)*(1-(.15-qs[1])/(.15-pilot[1]))
                row[species]["relative_estimate_nonmultiple"]=values(inferred)
                same(inferred,dist[np.array([1,2,4,5])].sum())
        if mode=="parity":
            same(meter[:,1],meter[:,2])
            row["true_k1_and_k2_indistinguishable_heats"]=values(meter[:,1])
            row["apparent_two_or_four_for_true_k1_or_k2"]=values(
                (.2+meter[0,1]+meter[1,1]-meter[2,1])/1.05)
        table[mode]=row
    same(table["old"]["pilot_heat_by_1_2_3"],[.15,.15,-.2])
    same(table["parity"]["pilot_heat_by_1_2_3"],[.15,-.2,.15])
    same(table["nothing"]["light"]["three_heats"],prior_output["rows"]["light_identical_pure"]["bath_reads_over_gap"])
    p=CFG["reference_choice"]
    good=tags(p,"coherent").reshape(6,2,3,3,3)
    bad=tags(p,"leaked").reshape(good.shape)
    same((abs(good)**2).sum(axis=(3,4)),(abs(bad)**2).sum(axis=(3,4)))
    rows=[]
    for p in CFG["absolute_trit_success"]:
        ptr=tags(p,"coherent")
        samples=np.sum(ptr.conj()*np.roll(ptr,-2,axis=0),axis=1)
        same(samples,frontier(p))
        same(best_guess(frontier(p)),p)
        rows.append({"correct_public_site_trit":values(p),"optimal_two_step_visibility":values(frontier(p)),
                     "false_nonmultiple_if_used_without_correction":values((2/3)*(1-frontier(p)))})
    err=prior_output["single_read_total_error_over_gap"]
    floor=prior_output["light_floor_after_angle_error"]
    margin=.525*floor*frontier(CFG["reference_choice"])-2*err
    assert margin>0
    return {"conditional_cases":table,"exact_tradeoff":rows,"old_error_box_gap_at_reference_p":values(margin),
            "site_fault_grant_return_cases":public_wiring(),"bath_QR_over_gap_endpoints":values(heat)}


if __name__=="__main__":
    op=argparse.ArgumentParser(description=__doc__)
    op.add_argument("--check",action="store_true")
    args=op.parse_args()
    result=calculate()
    if args.check:
        if result!=json.loads(OUT.read_bytes()):
            raise ValueError("1851 recorded results differ")
        print("1851 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
