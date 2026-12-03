"""Two loaded physical controls of the same ordered loops. All path readings are joint counts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def swap_from_bilinears(d):
    units = np.eye(d*d).reshape(d,d,d,d)
    return sum(np.kron(units[i,j],units[j,i]) for i in range(d) for j in range(d))


def source_with_shadows(hidden):
    # Schmidt matrix with rows (A,B,H) and columns (Abar,Bbar,H-shadow).
    return np.kron(np.eye(9)/3, hidden)


def read_paths(word0, word1, initial):
    v0, v1 = (word @ initial for word in (word0, word1))
    assert all(abs(np.vdot(v,v)-1)<1e-12 for v in [v0,v1])
    overlap = np.vdot(v0,v1)
    plus_x = np.linalg.norm((v0+v1)/2)**2
    plus_y = np.linalg.norm((v0-1j*v1)/2)**2
    assert abs(overlap-(2*plus_x-1 + 1j*(2*plus_y-1)))<2e-12
    return overlap


def interferometer(u, v, switch, initial):
    # The actual fixed-site swap is used twice. I and empty clock slots are omitted.
    same_v = v @ switch @ switch
    split_v = switch @ v @ switch
    result = {}
    for key, block in [("same",same_v),("split",split_v)]:
        result[key] = read_paths(block @ u, u @ block, initial)
    return result


def serialize_readings(values):
    sm, sp = values["same"],values["split"]
    return {"raw_same_X_Y_plus":[(1+sm.real)/2,(1+sm.imag)/2],
            "raw_split_X_Y_plus":[(1+sp.real)/2,(1+sp.imag)/2],
            "m_same":[sm.real,sm.imag],"m_split":[sp.real,sp.imag],
            "ratio":[(sm/sp).real,(sm/sp).imag],"ratio_magnitude":abs(sm/sp)}


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["loop_input"])
    frozen = read(cfg["loop_reference_results"])
    source = read(cfg["source"])
    assert source["root_center_charge"]==2
    wire = runpy.run_path(str(HERE/cfg["physical_loop_program"]))
    gate = wire["gate_as_transporter"]
    phases = old["logarithm_phases_over_2pi"]
    edges = old["oriented_edges"]
    d = 3
    identity = np.eye(d)
    swap = swap_from_bilinears(d)
    assert np.allclose(swap @ swap,np.eye(9))
    xi, zi = gate(1,"U",phases),gate(1,"V",phases)
    omega_bar = np.exp(-2j*np.pi/3)
    # A real neutral four-level device contains an idle level and a Weyl qutrit.
    hidden_u, hidden_v = (np.zeros((4,4),dtype=complex) for _ in range(2))
    hidden_u[0,0]=hidden_v[0,0]=1
    hidden_u[1:,1:],hidden_v[1:,1:]=xi,zi
    pc = cfg["neutral_idle_sector_probability"]
    hidden = np.zeros((4,2),dtype=complex)
    hidden[0,0], hidden[1,1] = math.sqrt(pc), math.sqrt(1-pc)
    state = source_with_shadows(hidden)
    z = read_paths(hidden_v @ hidden_u,hidden_u @ hidden_v,hidden)
    assert abs(z-(pc+(1-pc)*omega_bar)) < 1e-12
    material_swap = np.kron(swap,np.eye(4))
    # Uncalibrated but repeatable static frame on B, transported in both branches.
    angle = 0.37
    frame = np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]])
    twisted = np.kron(np.kron(frame,frame.conj().T) @ swap,np.eye(4))
    cases = {}
    for i,(u_setting,v_setting) in enumerate(old["held_out_pulse_settings_U_V"]):
        for ea in range(d):
            for eb in range(d):
                flux = [ea]*3+[eb]*3
                u,steps_u = wire["physical_path"]([("U",u_setting)],flux,edges,phases)
                v,steps_v = wire["physical_path"]([("V",v_setting)],flux,edges,phases)
                assert steps_u==steps_v==6
                assert np.allclose(u,gate(u_setting,"U",phases)) and np.allclose(v,gate(v_setting,"V",phases))
        joint_u = np.kron(np.kron(u,identity),hidden_u)
        joint_v = np.kron(np.kron(v,identity),hidden_v)
        rows = interferometer(joint_u,joint_v,material_swap,state)
        compare = interferometer(joint_u,joint_v,twisted,state)
        t = complex(*frozen["settings"][i]["forward"]["normalized_complex_order_overlap"])
        assert abs(rows["same"]-z*t)<1e-10 and abs(rows["split"]-z)<1e-10
        assert max(abs(compare[k]-rows[k]) for k in rows)<1e-12
        cases[str(v_setting)] = serialize_readings(rows)
    empty_material = interferometer(np.kron(np.eye(9),xi),np.kron(np.eye(9),zi),
            np.kron(swap,identity),source_with_shadows(np.eye(3)[:,0:1]))
    assert abs(empty_material["same"]-omega_bar)<1e-12
    assert abs(empty_material["same"]-empty_material["split"])<1e-12
    # Actual label-dependent gates, using a physically marked one-dimensional subspace.
    guard = np.diag([0.,0.,1.])
    pick = np.kron(guard,identity)
    no = np.eye(9)-pick
    gu = np.kron(no,identity) + np.kron(pick,xi)
    gv = np.kron(no,identity) + np.kron(pick,zi)
    guard_state = source_with_shadows(np.eye(3)[:,0:1])
    guarded = interferometer(gu,gv,np.kron(swap,identity),guard_state)
    assert abs(guarded["same"] - (2+omega_bar)/3)<1e-12
    assert abs(guarded["split"] - (8+omega_bar)/9)<1e-12
    # Independent experiment with only the loaded U loop, comparing A with its retained conjugate.
    v_abhr = (gu @ guard_state).reshape(d,d,d,d,d)
    shadow_amplitude = np.einsum("ijkil->jkl", v_abhr) / math.sqrt(d)
    return_pair = float(np.linalg.norm(shadow_amplitude)**2)
    assert abs(return_pair-5/9)<1e-12
    # The same two S pulses placed once at the midpoint in both order arms is a different control.
    naive_v0 = swap @ np.kron(zi,identity) @ swap @ np.kron(xi,identity)
    naive_v1 = swap @ np.kron(xi,identity) @ swap @ np.kron(zi,identity)
    naive = read_paths(naive_v0,naive_v1,np.eye(9)/3)
    assert abs(naive)<2e-12
    e = cfg["error_contract"]
    arm_err = 12*e["per_charged_hop_isometry_norm"]+2*e["per_colour_exchange_isometry_norm"]
    common = 2*arm_err+2*e["loaded_source_half_trace_distance"]+e["net_complex_readout_padding_and_frame_error"]
    shots = cfg["per_quadrature_ready_trials"]
    sample = 2*math.sqrt(math.log(8/cfg["familywise_failure_probability"])/shots)
    total = common+sample
    ratio_radius = (2*total+e["inter_run_neutral_complex_factor_difference"])/(abs(z)-total)
    assert 2*ratio_radius<math.sqrt(3)/6
    hop_time = math.pi/2
    ts = math.pi/(2*cfg["exchange_energy_over_hop_energy"])
    return {"same_and_split":cases,"neutral_overlap":[z.real,z.imag],"neutral_visibility":abs(z),
            "entirely_neutral_false_positive":serialize_readings(empty_material),
            "nonproduct_coupling":{**serialize_readings(guarded),"isolated_U_shadow_test":return_pair},
            "unconditional_midpoint_swap_split_control_same_clock_but_wrong": [naive.real,naive.imag],
            "resources_per_arm":{"centre_neutral_flux_sectors_checked":9,"charged_full_hops":12,
                "actual_internal_swaps":2,"extra_control_slots":6,"total_non_idle_time_in_hbar_over_J":12*hop_time+2*ts,
                "total_padded_time_in_hbar_over_J":12*hop_time+6*ts},
            "finite":{"per_arm_isometry_error":arm_err,"each_complex_systematic":common,
                "each_complex_sampling_radius":sample,"each_complex_total":total,
                "worst_reported_ratio_radius_at_registered_visibility":ratio_radius,
                "min_half_setting_imag_margin_even_for_displaced_estimate":math.sqrt(3)/6-2*ratio_radius,
                "ready_trials_per_setting":4*shots}}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    if isinstance(value,float):
        return 0.0 if abs(value)<1e-12 else float(f"{value:.11g}")
    return value


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data = rounded(calculate())
    body = json.dumps(data,ensure_ascii=False,indent=2)+"\n"
    if ap.parse_args().check:
        assert data==read("results.json"),"stored results differ"
    else:
        (HERE/"results.json").write_text(body,encoding="utf-8")
    print("1884 verified",hashlib.sha256(body.encode()).hexdigest()[:12])
