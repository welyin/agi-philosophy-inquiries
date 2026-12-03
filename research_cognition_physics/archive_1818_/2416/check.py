"""Round 2416. Exact local thermometer rates versus separately evolved geometry."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent


def weights_from_rates(rates, n, total):
    running = F(1)
    weights = [running]
    for k in range(1,min(n,total)+1):
        running *= rates[total-k+1]
        weights.append(math.comb(n,k)*running)
    return sum(weights)


def shape_prediction(rates, total):
    w4,w6 = (weights_from_rates(rates, n, total) for n in (4,6))
    return w6/(w4+w6)


def probes(d):
    total = d["quanta_including_parked_slots_and_probe"]
    size = 2*d["slots_per_branch"]
    ticks = d["calibration_ticks"]
    memory = F(size-2,size)**ticks
    stationary = {l:F(l,size+1-l) for l in range(1,total+1)}
    observed = {}
    for same in (1,-1):
        rates = {}
        values = []
        for l in range(1,total+1):
            absorption = F(l,size)*(1+same*memory)
            emission = 1-F(l-1,size)*(1+same*memory)
            ratios = absorption/emission
            rates[l] = ratios
            values.append([l, round(float(absorption),12),round(float(emission),12),
                           round(float(ratios),12)])
        estimate = shape_prediction(rates,total)
        observed[same] = (rates,estimate,values)
    # C(6,j)/C(4,j) increases with j; each new ratio reweights the higher suffix.
    low = shape_prediction(observed[-1][0],total)
    high = shape_prediction(observed[1][0],total)
    assert low<=shape_prediction(stationary,total)<=high
    e = F(d["probability_half_width_for_rates"])
    low_rates,high_rates = {},{}
    for l in range(1,total+1):
        a,b = F(l,size),1-F(l-1,size)
        ea = e+a*memory
        eb = e+F(l-1,size)*memory
        low_rates[l] = max(0,a-ea)/(b+eb)
        high_rates[l] = (a+ea)/(b-eb)
    return stationary, {
        "calibration_relaxation_factor":float(memory),
        "rates_by_l_absorb_emit_ratio_at_loaded_station":observed[1][2],
        "rates_by_l_absorb_emit_ratio_at_opposite_station":observed[-1][2],
        "stationary_ratios_l1_to_l6":[str(stationary[l]) for l in range(1,total+1)],
        "inferred_entropy_loss_for_k1_to_k6_in_kB":
            [round(math.log(math.comb(size,total)/math.comb(size,total-k)),10) for k in range(1,total+1)],
        "predicted_shape6_interval_96_ticks_infinite_samples":[float(low),float(high)],
        "raw_rate_error_001_and_finite_ticks_example_shape6_interval":
          [float(shape_prediction(low_rates,total)),float(shape_prediction(high_rates,total))],
        "hoeffding_sufficient_iid_replays_per_rate":
           math.ceil(math.log(2*d["calibration_rate_groups"]/float(F(d["joint_failure_probability_for_example_sample_budget"])))/(2*float(e)**2)),
    }


def geometry(total, cutoffs):
    states = [(g,a,f) for g in (4,6) for f in range(min(total,g)+1)
              for a in range(total-f+1) if max(a,total-f-a)<=8]
    ids = {state:i for i,state in enumerate(states)}
    denom=512
    edges=[]
    weights=[]
    for i,(g,a,f) in enumerate(states):
        b=total-a-f
        transitions=[((g,a+1,f),2*(8-a)*b),((g,a-1,f),2*a*(8-b)),
                     ((g,a-1,f+1),2*a*(g-f)),((g,a+1,f-1),2*(8-a)*f)]
        if f==0:
            transitions.append(((10-g,a,f),128))
        row=[(ids[s],w) for s,w in transitions if w]
        row.append((i,denom-sum(w for _,w in row)))
        assert all(w>0 for _,w in row)
        edges.append(dict(row))
        weights.append(math.comb(8,a)*math.comb(8,b)*math.comb(g,f))
    for i,row in enumerate(edges):
        for j,w in row.items():
            assert w*weights[i]==weights[j]*edges[j][i]
    overall=sum(weights)
    target=F(sum(w for (g,_,_),w in zip(states,weights) if g==6),overall)
    assert target==F(math.comb(22,total), math.comb(20,total)+math.comb(22,total))
    out={}
    last_tv=[]
    for name,active_a in (("A",total),("B",0)):
        v=[0]*len(states)
        for g in (4,6):
            v[ids[g,active_a,0]]=1
        n_paths=2
        result=[]
        for t in range(max(cutoffs)+1):
            if t in cutoffs:
                shape6=F(sum(count for (g,_,_),count in zip(states,v) if g==6),n_paths)
                tv=F(sum(abs(count*overall-n_paths*w) for count,w in zip(v,weights)),2*n_paths*overall)
                assert abs(shape6-target)<=tv
                result.append([t,round(float(shape6),12),round(float(shape6-target),12),float(tv)])
                if t==max(cutoffs):
                    last_tv.append(tv)
            if t==max(cutoffs):
                break
            nx=[0]*len(states)
            for i,number in enumerate(v):
                for j,w in edges[i].items():
                    nx[j]+=number*w
            v=nx
            n_paths*=denom
        assert sum(v)==n_paths
        out[name]=result
    return target,{"counted_macro_states":len(states),"microstates_in_open_shell":overall,
                  "rows_ticks_p6_signed_error_TV_of_macrostate":out,
                  "both_initial_allocations_final_TV_less_than_1e_8": all(v<F(1,10**8) for v in last_tv)}


def run():
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old=json.loads((HERE/d["old_two_shape_inputs"]).read_text(encoding="utf-8"))
    assert old["permanent_face_ports"]==8 and len(old["shape6_active_ports"])==6
    geom=json.loads((HERE/d["old_shape_areas"]).read_text(encoding="utf-8"))
    total = d["quanta_including_parked_slots_and_probe"]
    ratios,cal=probes(d)
    target,dynamics=geometry(total,d["geometry_cutoffs"])
    assert shape_prediction(ratios,total)==target
    constant={i: ratios[total] for i in ratios}
    const=shape_prediction(constant,total)
    return {"thermometer":cal,"independent_geometry_kernel":dynamics,
            "exact_shape6_prediction":str(target),"decimal_shape6_prediction":float(target),
            "single_bin_temperature_extrapolation":float(const),
            "error_single_temperature_extrapolation":float(const-target),
            "mean_area_in_first_locked_seam":round(float(target)*geom["per_label_measured_six_area"][0]
                     +(1-float(target))*geom["old_total_area"],10),
            "fresh_entropy_bits_per_single_96_step_rate_replay":d["calibration_address_bits_per_tick"]*
                     d["calibration_ticks"]+3,
            "fresh_entropy_bits_2048_step_geometry_replay_including_initial_shape":1+
                     d["geometry_selector_bits_per_tick"]*max(d["geometry_cutoffs"])}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    encoded=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    p=HERE/"results.json"
    if args.check:
        if p.read_bytes()!=encoded:
            raise SystemExit("results.json differs")
    else:
        with p.open("xb") as f:
            f.write(encoded)
    print("2416 main",hashlib.sha256(encoded).hexdigest()[:12])

