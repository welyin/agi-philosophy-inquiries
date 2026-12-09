"""Transport a single eight-state phase wheel with a recoiling source on the finite ladder."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
COL = np.tile(np.arange(-2, 3), 3)
IDENT = np.eye(15)


def upstream(cfg):
    path = (HERE/cfg["recoil_model"]).resolve()
    mod = importlib.util.spec_from_file_location("recoil2932", path.with_name("check.py"))
    old = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(old)
    recoil = json.loads(path.read_bytes())
    model = json.loads((path.parent/recoil["previous_source"]).read_bytes())
    supply = json.loads((path.parent/recoil["original_material"]).read_bytes())
    calibrated = json.loads((path.parent/recoil["original_receipts"]).read_bytes())
    assert supply["central_counts"] == cfg["source_inventory"] and sum(cfg["source_inventory"]) == 32
    return old, recoil, model, calibrated["forward_source_imaginary"]


def build(orbital, tick, teeth, q, b, delta, verify):
    # The forward shifts on the four edges determine the mechanical dial at each column.
    dial = np.r_[0,np.cumsum(tick)]
    dial -= dial[2]
    by_site = np.tile(dial,3)
    z = np.exp(2j*np.pi*np.arange(teeth)/teeth)
    optical = np.exp(1j*q*COL)
    flip = b*np.diag(optical*z[by_site % teeth])
    effective = np.block([[orbital+delta/2*IDENT, flip],
                          [flip.conj().T, orbital.conj()-delta/2*IDENT]])
    if verify:
        wheel_id = np.eye(teeth, dtype=complex)
        shift = np.roll(wheel_id,1,axis=0)
        rotation = np.diag(z)
        assert np.allclose(shift.T@rotation@shift,z[1]*rotation)
        # A single mobile phase reference in a shift eigenstate produces the wheel readout Z.
        reference = np.conj(z)/math.sqrt(teeth)
        for r in range(teeth):
            assert np.allclose(np.linalg.matrix_power(shift,r)@reference,z[r]*reference)
        # Direct site x wheel construction, separately including the recoil source index.
        shift_edges = [np.linalg.matrix_power(shift,int(t)) for t in tick]
        hop = np.zeros((15*teeth,15*teeth), dtype=complex)
        low = np.zeros_like(hop)
        for i in range(15):
            for j in range(i+1,15):
                if not orbital[j,i]:
                    continue
                gear = shift_edges[COL[i]+2] if j==i+1 else wheel_id
                s, d = slice(i*teeth,(i+1)*teeth),slice(j*teeth,(j+1)*teeth)
                hop[d,s] = orbital[j,i]*gear
                low[d,s] = orbital[j,i].conj()*gear
        hf = np.kron(b*np.diag(optical),rotation)
        unit = np.eye(15*teeth)
        physical = np.block([[hop+hop.conj().T+delta/2*unit,hf],
                             [hf.conj().T,low+low.conj().T-delta/2*unit]])
        # Embedding is computational basis selection. No postselection or small-angle limit.
        indices = (np.arange(15)*teeth + by_site % teeth)
        idx = np.r_[indices,15*teeth+indices]
        rest=np.setdiff1d(np.arange(30*teeth),idx)
        assert np.max(np.abs(physical[np.ix_(idx,idx)] - effective)) < 1e-13
        assert np.count_nonzero(physical[np.ix_(rest,idx)]) == 0
    return effective, dial.tolist()


def receipt(ham, delta, b, time, p, q):
    evals, ref = np.linalg.eigh([[delta/2,b],[b,-delta/2]])
    low, high = ref.T
    gap = float(evals[1]-evals[0])
    initial = np.kron(low, IDENT[:,7])
    e, u = np.linalg.eigh(ham)
    wave = (u @ (np.exp(-1j*time*e)*(u.conj().T@initial))).reshape(2,15)
    pop=float(np.linalg.norm(high@wave)**2)
    plus=float(np.linalg.norm(wave[0])**2)
    pin=p+q*low[0]**2
    pout=p+q*plus
    return {"energy_ticket_probability":pop,"receiver_energy":pop*gap,"receiver_gap":gap,
            "support_momentum_change":float(pout-pin)}


def evaluate(cfg):
    old,r,prev,weights=upstream(cfg)
    prior=json.loads((HERE/cfg["old_results"]).read_bytes())["original_32_source_material_settings"]
    N=cfg["carried_wheel_teeth"]
    angle=2*np.pi/N
    p0=2*np.pi/r["length"]
    q0=(r["positive_beam_mode"]-r["negative_beam_mode"])*p0
    b=r["origin_resonant_half_gap"]
    v=prev["vertical_coupling"]
    orbital=old.orbital(v,prev["conditional_middle_row_phase"],weights)
    time=cfg["test_hold_time"]
    assert math.isclose(time,prev["proper_exposure"]) and r["spacing"]==r["hbar"]==1
    choices={"one_tooth":[cfg["first_right_step_count"]]*4,"outer_slip":[2,1,1,2],"wheel_disengaged":[0]*4}
    assert choices["outer_slip"][0]-choices["one_tooth"][0] == cfg["outer_extra_tick_control"]
    rows=[]
    for sign in cfg["beam_handedness"]:
        q=sign*q0
        for mode in cfg["full_stationary_and_moving_modes"]:
            p=mode*p0
            delta=p*q/r["support_mass"]
            entry={"kick":q,"support_base_momentum":p,"delta":delta}
            for name,ticks in choices.items():
                h,dial=build(orbital,ticks,N,q,b,delta,verify=True)
                data=receipt(h,delta,b,time,p,q)
                data["dial_from_left"]=dial
                entry[name]=data
                if name=="wheel_disengaged":
                    same=next(row for row in prior if math.isclose(row["kick"],q) and math.isclose(row["initial_support_momentum_minus_branch"],p))
                    assert math.isclose(data["energy_ticket_probability"],same["joint_excitation_probability"],abs_tol=1e-12)
            rows.append(entry)
    local=[]
    for name,ticks in choices.items():
        count=sum(ticks[2:])
        phase=cfg["shuttle_central_to_heldout_column"]*q0+count*angle
        prob=math.sin(b*time)**2*math.sin(phase)**2
        local.append({"layout":name,"right_two_step_dial":count,"installed_plus_beam_phase":phase,
                      "local_station_return_ticket_probability":prob,"mean_energy":2*b*prob})
    dk=(r["spacing"]*r["momentum_transfer_error"]+q0*r["spacing_error"]
        +r["momentum_transfer_error"]*r["spacing_error"])/r["hbar"]
    db=r["origin_half_gap_error"]
    old_H=r["rest_hamiltonian_error"]+r["net_differential_detuning_error"]/2+db+(b+db)*2*dk
    new_H=2*1.25*cfg["coherent_hop_wheel_action_error"]+(b+db)*cfg["mobile_flip_rotor_operator_error"]
    shot=math.sqrt(math.log(2*cfg["bernoulli_settings_budget"]/cfg["joint_sampling_failure"])/(2*cfg["all_launches_each"]))
    eps=2*time*(old_H+new_H)+2*3.2*r["clock_time_error"]+r["prepared_state_trace_error"]+r["terminal_effect_error"]+shot+cfg["transport_and_origin_readout_total_extra_event_error"]
    near=rows[0]["outer_slip"]["energy_ticket_probability"]-rows[0]["one_tooth"]["energy_ticket_probability"]
    reverse=rows[2]["one_tooth"]["energy_ticket_probability"]-rows[2]["outer_slip"]["energy_ticket_probability"]
    assert near < 2*eps < reverse and local[0]["local_station_return_ticket_probability"]-local[1]["local_station_return_ticket_probability"]>2*eps
    return {"pinned_round_trip":local,"bulk":rows,"uniform_upper_probability_error":eps,
            "new_H_operator_budget":new_H,"original_H_operator_budget":old_H,"sampling_error":shot,
            "full_physical_dimension_per_original_cargo_spin":30*N,"invariant_dimension":30}


def check(actual, saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for k in actual:
            check(actual[k],saved[k])
    elif isinstance(actual,list):
        assert len(actual)==len(saved)
        for v,w in zip(actual,saved):
            check(v,w)
    elif isinstance(actual,str):
        assert actual==saved
    else:
        assert math.isclose(actual,saved,rel_tol=2e-9,abs_tol=2e-12),(actual,saved)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    out=HERE/"results.json"
    if args.write:
        out.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    else:
        check(output,json.loads(out.read_bytes()))
    print("2933: wheel sectors, actual-origin receipts and upstream recoil regression checked")
