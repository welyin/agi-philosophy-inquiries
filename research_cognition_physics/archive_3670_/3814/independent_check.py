"""Energy-conserving two-state switch with a shared, finite flag."""
import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flag_swap(row):
    b,l,r,f = row
    return (b,r,l,f) if f else row


def marked_flip(row):
    b,l,r,f = row
    return b,l,r,f ^ int((b,l,r)==(1,1,0))


def exact(row):
    return flag_swap(marked_flip(flag_swap(row)))


def summarize(q, mode):
    triples = tuple(itertools.product((0,1), repeat=3))
    final_records = defaultdict(float)
    moments = [0.,0.]
    both = 0.
    by_flag = defaultdict(float)
    for first, second in itertools.product(triples,repeat=2):
        weight = q**sum(first+second)*(1-q)**(6-sum(first+second))
        flag = 0
        final_groups = []
        gains = []
        for i, group in enumerate((first,second)):
            if mode=="fresh":
                flag=0
            row=group+(flag,)
            out=exact(flag_swap(row) if mode=="alternate" else row)
            flag=out[3]
            gains.append(out[2]-group[2])
            moments[i]+=weight*gains[-1]
            final_groups.extend(out[:3])
        if mode=="reuse":
            assert sum(gains)==flag and gains!=[1,1]
        if gains==[1,1]:
            both+=weight
        by_flag[flag]+=weight
        final_records[tuple(final_groups)+(flag,)]+=weight
    assert math.isclose(sum(final_records.values()),1.,abs_tol=1e-13)
    return moments,both,by_flag[1],final_records


def calculate():
    config=read(HERE/"independent_inputs.json")
    previous=(HERE/config["previous"]).resolve()
    cfg=read(previous)
    base=read(previous.parent/cfg["base"])
    mech=read(previous.parent/cfg["mechanics"])
    energy=base["Planck_Js"]*read(previous.parent/cfg["source"])["marker_gap_Hz"]
    q=1/(1+math.exp(energy/(base["Boltzmann_J_per_K"]*mech["temperature_K"])))
    flag_trigger=q*q*(1-q)
    active=dict(zip(map(tuple,config["active_pair"]),map(tuple,reversed(config["active_pair"]))))
    rows=list(itertools.product((0,1),repeat=4))
    for row in rows:
        out=exact(row)
        assert out==active.get(row,row) and exact(out)==row
        assert sum(out[:3])==sum(row[:3])
        assert sum(exact(flag_swap(row))[:3])==sum(row[:3])
        if row[3]==0:
            assert exact(flag_swap(row))==out
    assert len({exact(flag_swap(row)) for row in rows})==16
    detail={}
    tables={}
    for mode in ("reuse","fresh","alternate"):
        gains,both,flag,records=summarize(q,mode)
        tables[mode]=records
        detail[mode]={"right_mean_gain_first_second":[round(x,12) for x in gains],
                      "both_positive":round(both,12),"final_used_flag_one":round(flag,12)}
    expected=(q*(1-q))**3
    assert math.isclose(detail["alternate"]["both_positive"],expected,abs_tol=1e-12)
    assert math.isclose(detail["fresh"]["both_positive"],flag_trigger**2,abs_tol=1e-12)
    for row in tables["reuse"].keys()|tables["alternate"].keys():
        assert abs(tables["reuse"][row]-tables["alternate"][row])<1e-13
    windows=[]
    for groups in config["budget_groups"]:
        decay=(1-2*flag_trigger)**groups
        p=0.
        for _ in range(groups):
            p=(1-p)*flag_trigger+p*(1-flag_trigger)
        assert math.isclose(p,(1-decay)/2,abs_tol=1e-13)
        windows.append({"groups":groups,"shared_flag_mean_cumulative_right_gain":round(p,12),
                        "shared_flag_right_gain_last_group":round(flag_trigger*(1-2*flag_trigger)**(groups-1),12),
                        "fresh_flags_mean_cumulative_right_gain":round(groups*flag_trigger,12)})
    width=cfg["common_occupation_halfwidth"]
    lo,hi=((x*(1-x))**3 for x in (q-width,q+width))
    return {"calibrated_occupation":round(q,12),"one_group_forward_probability":round(flag_trigger,12),
            "energy_per_unit_J":float(f"{energy:.12g}"),"two_groups":detail,"shared_flag_windows":windows,
            "alternate_two_positive_range_if_occupation_uncertainty_as_before":[round(lo,12),round(hi,12)],
            "per_model_event_readout_error_must_be_below_for_separation":round(lo/2,12),
            "all_gate_basis_rows":len(rows),
            "two_group_final_only_distribution_TV_reuse_versus_alternate":0.0}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert result==read(path)
    else:
        with path.open("x",encoding="utf8",newline="\n") as handle:
            handle.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))
