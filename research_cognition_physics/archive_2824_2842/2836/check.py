import argparse
import json
import math
from pathlib import Path

import numpy as np


q=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text(encoding="utf8"))


def compute():
    cfg=read(q/"inputs.json")
    d=read(q/cfg["receiver_units"])["old_receiver_gap_GeV"]
    beam=read(q/cfg["beam"])
    available=beam["beam_energy_per_block_GeV"]+cfg["max_cheap_auxiliary_work_GeV"]
    assert 32 < d/available < 34
    g=cfg["gate_exchange_GeV"]
    det=g*cfg["absolute_detuning_upper_in_units_of_gate"]
    ratio=det/(2*g)
    t=cfg["relative_pulse_duration_error"]
    # The Rabi phase deviation throughout the signed timing/detuning rectangle.
    phase_err=(np.pi/2)*(t+(1+t)*(math.sqrt(1+ratio**2)-1))
    prob_error=1-math.cos(phase_err)**2/(1+ratio**2)
    new_error=prob_error+cfg["flag_routing_error"]
    mean_rows=[]
    for c in read(q/cfg["thermal"])["rows"]:
        p=c["population"]
        mean_rows.append(dict(population=p,signed_work_gained_by_D_per_trigger_GeV=d*(1-2*p),
                              mean_work_stock_retained_levels_per_trigger=2*p,
                              positive_work_event_given_trigger=1-p))
    nominal = beam["candidates"]["real_scale"]["nominal"]
    first = nominal["first_bin_flips_D"]
    for case in mean_rows:
        case["energy_received_by_D_per_incident_block_GeV"] = first*case["signed_work_gained_by_D_per_trigger_GeV"]
    min_lock = min(v["certified"]["two_bin_locked"][0] for v in beam["candidates"].values())
    gain = min(1-2*x["population"] for x in mean_rows)
    share_gap = beam["positive_gaps"]["share_from_hot_flip"]-2*new_error/(min_lock*gain)
    assert share_gap > .059
    return dict(nominal_first_bin_absolute_lock=first,thermal_share_gap_after_two_new_gate_errors=share_gap,
                physical_gap_GeV=d,max_spendable_under_cheap_contract_GeV=available,
                deficit_in_full_beam_blocks=d/available,matched_gate_duration_s=math.pi*6.582119569e-25/(2*g),
                maximal_relative_lapse_difference_without_retuning=det/d,conditional_error_due_to_detuning_and_timing=prob_error,
                additional_total_probability_error_each_weak_row=new_error,
                conditional_work_rows=mean_rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args();d=compute()
    out=q/"results.json"
    if args.check:
        old=read(out)
        for k in d.keys()-{"conditional_work_rows"}:np.testing.assert_allclose(d[k],old[k],rtol=2e-12,atol=1e-25)
        for a,b in zip(d["conditional_work_rows"],old["conditional_work_rows"]):
            for k in a:np.testing.assert_allclose(a[k],b[k],rtol=2e-12)
    else:out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2836: cashable energy deficit and finite-resonance matched work for the very same weak-event receiver")
