"""Independent material clock conversion and a Bell-pointer statevector simulation."""
import argparse
import json
import math
from decimal import Decimal as D, ROUND_CEILING
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

def load(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=D)

def clock_and_inventory(cfg):
    calibration = load(ROOT / "../archive_2824_2842/2834/results.json")
    clocks = load(ROOT / "../archive_2777_2786/2782/inputs.json")
    docks = load(ROOT / "../archive_2777_2786/2777/inputs.json")
    relay = load(ROOT / "../archive_2777_2786/2784/inputs.json")
    colour = load(ROOT / "../archive_2843_2853/2853/results.json")
    # Recover the old time unit from the independently published high-gap calibration.
    gap = calibration["old_receiver_gap_GeV"] * D(clocks["gap"]) / D("3.2")
    cold_time = cfg["hbar_GeV_s"] * D(clocks["gap"]) / gap
    new_time = cold_time * cfg["rail_time_scale_factor"]
    slot = new_time * docks["clock_slot"]
    contact = cfg["local_exchange_duration_s"]
    anchor = relay["relay_index_zero_based"]
    hops = [x[anchor] for x in docks["one_way_exchange_counts"]]
    one_trip = sum(hops) + relay["relay_turn_slots"]
    fired = relay["sender_gates_slots"] + one_trip + relay["receiver_gates_slots"]
    returned = fired + one_trip
    signed = returned + relay["sender_correction_slots"]
    early_end = new_time * relay["early_deadline"]
    late_end = new_time * relay["late_deadline"]
    witness = [early_end - (2*contact+slot*fired), contact + slot*returned-early_end,
               late_end - (2*contact+slot*signed)]
    assert min(witness) > 0
    c = cfg["physical_light_speed_m_s"]
    speeds = []
    for dock, count in zip(docks["relation_docks"],hops):
        dist = sum((D(v)-D(w))**2 for v,w in zip(dock,docks["anchors"][anchor])).sqrt()
        speeds.append(float((dist / D(clocks["c"]))/(count*docks["clock_slot"])))
    assert max(speeds) < 1
    pmin,pmax = colour["one_way_all_trials_probability_interval"]
    delta = cfg["preparation_instrument_half_diamond_error"]
    post = D(str(math.pi))*cfg["fractional_contact_area_error"] + late_end*cfg["total_residual_halfwidth_GeV"]/cfg["hbar_GeV_s"] + cfg["conditional_gate_and_transport_half_diamond_error"]
    allerr = delta+pmax*post
    signal = pmin/2-2*allerr
    # Bernoulli event = colour success and plus parity. All failures retained as zero.
    max_event_mean = pmax + delta
    err = signal/4
    repetitions = ((2*max_event_mean + 2*err/3) * D(80).ln()/err**2).to_integral_value(rounding=ROUND_CEILING)
    required_cells = (gap/D(cfg["single_cell_gap_cap_GeV"])).to_integral_value(rounding=ROUND_CEILING)
    old_window = cold_time*relay["late_deadline"]
    return {"energy_gap_GeV":float(gap),"cells_per_rail_lower":int(required_cells),
            "old_deadline_s":float(old_window),
            "source_lower_over_old_deadline":float(colour["physical_lower_time_s_excluding_readout_and_pumps"]/old_window),
            "relay_hops_slots":hops,"arrival_slots":[fired,returned,signed],
            "path_speed_over_c":speeds,"new_length_unit_m":float(c*new_time/D(clocks["c"])),
            "early_decode_slack_s":float(witness[0]),"early_return_exclusion_s":float(witness[1]),
            "late_decode_slack_s":float(witness[2]),"p_success_lower":float(pmin-delta),
            "post_error_upper":float(post), "conditional_error_upper":float(post+delta/(pmin-delta)),
            "all_denominator_early_late_parity_gap_lower":float(signal),
            "binary_sampling_independent_pairs_per_menu_95pct":int(repetitions)}

def process():
    # One-hot occupation code; neither the neutral register nor an outside reference is measured.
    readout = []
    X = np.array([[0.,1.],[1.,0.]])
    H = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    bell = np.eye(2)/np.sqrt(2)
    for r in (0,1):
        for s in (0,1):
            raw,final = [], []
            for j in range(3):
                # The number-conserving local swap writes j as rail j and resets the neutral register.
                rail = np.eye(3)[j]
                active = int(rail[1])
                for b in range(2):
                    after_cnot = (X@bell if active else bell)
                    remote = after_cnot[r]
                    remote = X@remote if r else remote
                    remote = np.diag([1.,(-1.)**b])@remote
                    amplitude = (H@remote)[s]
                    raw.append(amplitude)
                    final.append(amplitude * (-1.)**(s*active))
            readout.append((np.array(raw), np.array(final)))
    gate = np.diag([1.,1.,1.,-1.,1.,1.])
    early = sum(np.outer(v,v) for v,_ in readout)
    late = sum(np.outer(v,v) for _,v in readout)
    ideal = np.outer(np.diag(gate),np.diag(gate))
    occupation = np.array([0,0,1,1,0,0])
    # Every matrix unit, hence every block of an input jointly held with arbitrary spectators.
    err_e = np.max(np.abs(early - ideal*(occupation[:,None] == occupation)))
    err_l = np.max(np.abs(late - ideal))
    assert max(err_e,err_l) < 1e-14
    psi = np.array([1,1,1,1,0,0])/2
    inp = np.outer(psi,psi)
    x01 = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]])
    parity = np.kron(x01,np.diag([1.,-1.]))
    proj = (np.eye(6)+parity)/2
    plus = [float(np.trace(proj @ (block*inp))) for block in [early,late]]
    assert np.allclose(plus,[.5,1.])
    # Lose the middle rail with its environment; verify the optimal syndrome-preserving recovery's Choi overlap.
    twin = np.eye(3).ravel()/np.sqrt(3)
    sectors = [np.diag([1.,0.,1.]),np.diag([0.,1.,0.])]
    fe = sum(abs(twin@np.kron(z,np.eye(3))@twin)**2 for z in sectors)
    return {"matrix_unit_error_early":float(err_e),"matrix_unit_error_late":float(err_l),
            "local_parity_plus_early_late":plus,"lost_middle_rail_recovery_fidelity":float(fe)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=load(HERE/"inputs.json")
    report={"calibration":clock_and_inventory(cfg),"branches":process()}
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        old=json.loads(target.read_text(encoding="utf-8"))
        assert old.keys()==report.keys()
        for group,rows in report.items():
            assert rows.keys()==old[group].keys()
            for key,value in rows.items():
                assert np.allclose(value,old[group][key],rtol=1e-12,atol=1e-20),key
    else:
        target.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report["calibration"]["late_decode_slack_s"],report["branches"]["local_parity_plus_early_late"])
