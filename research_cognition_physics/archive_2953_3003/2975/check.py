"""Finite time center controls on the original six-state matter, with independent heat and force ports."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unitary(h, duration):
    e, u = np.linalg.eigh(h)
    return (u*np.exp(-1j*duration*e)) @ u.conj().T


def mean(rho, op):
    return float(np.sum(rho*op.T).real)


def conjugate(u, rho):
    return u @ rho @ u.conj().T


def reduce_ab(rho):
    return np.trace(rho.reshape(36, 6, 36, 6), axis1=1, axis2=3)


def distance(rho, sigma):
    return float(np.sum(abs(np.linalg.eigvalsh(rho-sigma)))/2)


def comm(a, b):
    return a@b-b@a


def pulse_ledger(initial, h, delta, tau):
    final = conjugate(unitary(h+delta, tau), initial)
    on, off = mean(initial, delta), -mean(final, delta)
    energy = mean(final-initial, h)
    assert abs(energy-on-off)<2e-12 and energy>-1e-12
    return final, dict(work_on=on, work_off=off, work_input=energy,
                       heat_to_single_bath_on_unharvested_reset=energy)


def main(cfg):
    old = read(cfg["previous_station"])
    base = (HERE/cfg["previous_station"]).resolve().parent
    src = module("native", base/old["original_operator"])
    _, dimer, q, _, _, _, _, _, _ = src.load()
    h, hop = dimer["H"], dimer["hop"]
    bare, bonds = src.operators(3, h, q)
    eye = np.eye(6)
    center = lambda op: np.kron(np.eye(36),op)
    def leafsum(op):
        return np.kron(np.kron(op,eye),eye)+np.kron(np.kron(eye,op),eye)
    x = json.loads((base/old["clearance"]).read_bytes())
    r = cfg["radius"]
    arm = read(cfg["previous_results"])[str(r)]["arm_interaction"]*(bonds[0,2]+bonds[1,2])
    H = bare+arm
    charge_pair = bonds[0,1]
    torque_scale = x["slope_at_zero"]*math.sqrt(r*r-(x["zero_spacing"]/2)**2)
    torque = -torque_scale*charge_pair
    E, U = np.linalg.eigh(H)
    assert E[-1]-E[0]<cfg["energy_range_guaranteed"]
    gaps = E[:, None]-E[None, :]
    tau = cfg["pulse_duration"]
    tunneling = -cfg["extra_tunnel"]*center(hop)
    docking = .1*center(hop)
    voltage = -cfg["phase_docking_strength"]*center(q)
    swap_c = unitary(center(hop), -math.pi/2)
    assert np.linalg.norm(swap_c@center(q)@swap_c.conj().T+center(q))<1e-12
    assert np.linalg.norm(comm(H+docking,voltage))<1e-12
    assert np.linalg.norm(comm(center(hop),charge_pair))<1e-12
    norm_comm = np.linalg.norm(comm(H,charge_pair),ord=2)
    assert norm_comm<=.4+1e-12
    eigen_obs = U.T@torque@U

    def change_evolution(delta):
        coeff = (U.T@delta@U)*eigen_obs.T
        def interval(a,b):
            phase = np.exp(-1j*(a+b)/2*gaps)*np.sinc((b-a)*gaps/(2*math.pi))
            return float(np.sum(coeff*phase).real)
        times = {str(t):interval(t,t) for t in cfg["delay_times"]}
        windows = {f"{lo:g}:{hi:g}":interval(lo,hi) for lo,hi in cfg["holdout_windows"]}
        return dict(delay=times,window=windows)

    def halfwidth(t):
        # Error bounding each laboratory arm individually, even for the sham.
        trace = 2*(old["thermal_generator_error_mod_identity"]+old["preparation_trace_distance"])
        trace += 2*((tau+t)*cfg["post_hamiltonian_norm_radius"]+cfg["integrated_pulse_operator_error"])
        return (torque_scale*(trace+norm_comm*cfg["read_clock_tolerance"])
                +old["angle_derivative_operator_error"]+old["each_mean_torque_read_error"]
                +cfg["unwanted_distant_pulse_or_meter_bias_each"])

    o = {}
    for temp in cfg["temperatures"]:
        w = np.exp(-(E-E[0])/temp)
        rho = (U*(w/w.sum()))@U.T
        equilibrium = mean(rho,torque)
        previous = read(cfg["previous_results"])[str(r)]["thermal_results"][str(temp)]["connected_torque"]
        assert abs(equilibrium-previous)<2e-12
        kick, ledger = pulse_ledger(rho,H,tunneling,tau)
        delta = kick-rho
        ideal = conjugate(swap_c,rho)
        assert distance(reduce_ab(rho),reduce_ab(ideal))<1e-12
        assert abs(mean(ideal-rho,1j*comm(H,torque)))<1e-13
        ideal_acceleration = -mean(ideal-rho,comm(H,comm(H,torque)))
        assert abs(ideal_acceleration - 2*mean(rho,comm(arm,comm(bare,torque))))<2e-12
        kick_work_parts = {name:mean(delta,op) for name,op in
                           [("leaves_bare",leafsum(h)),("center_bare",center(h)),("both_arms",arm)]}
        assert abs(sum(kick_work_parts.values())-ledger["work_input"])<2e-12
        dock_a, book_a = pulse_ledger(rho,H,docking+voltage,tau)
        dock_b, book_b = pulse_ledger(rho,H,docking,tau)
        dock_delta = dock_a-dock_b
        dab = distance(reduce_ab(dock_a),reduce_ab(dock_b))
        assert dab<1e-12 and np.linalg.norm(dock_a-conjugate(unitary(voltage,tau),dock_b))<2e-12
        o[str(temp)] = dict(equilibrium_torque=equilibrium,finite_tunnel=change_evolution(delta),
            finite_tunnel_work=ledger,at_release_work_parts=kick_work_parts,
            finite_tunnel_release_ab_trace_distance=distance(reduce_ab(kick),reduce_ab(rho)),
            instantaneous_swap_initial_acceleration=ideal_acceleration,
            instantaneous_swap_injected_energy=mean(ideal-rho,H),
            phase_after_tunnel_docking=change_evolution(dock_delta),phase_work=book_a,phase_sham_work=book_b,
            phase_extra_work=book_a["work_input"]-book_b["work_input"])
    error = {f"{a:g}:{b:g}":2*halfwidth(b) for a,b in cfg["holdout_windows"]}
    # Compare energy deposited on two otherwise identical resets using fresh copies.
    # The absolute energy origin may be chosen at the middle of the measured spectrum.
    prep_norm = 2*(old["thermal_generator_error_mod_identity"]+old["preparation_trace_distance"])
    driven_norm = prep_norm+2*(tau*cfg["post_hamiltonian_norm_radius"]
                               +cfg["integrated_pulse_operator_error"])
    heat_error = (cfg["energy_range_guaranteed"]*(prep_norm+driven_norm)
                  +4*cfg["post_hamiltonian_norm_radius"]+2*cfg["independent_full_energy_read_error_each"])
    assert o["0.7"]["finite_tunnel"]["window"]["8:12"]>error["8:12"]
    assert o["0.4"]["finite_tunnel"]["window"]["8:12"]>error["8:12"]
    assert 0<o["0.7"]["phase_after_tunnel_docking"]["delay"]["8"]<2*halfwidth(8)
    return dict(arm=read(cfg["previous_results"])[str(r)]["arm_interaction"],torque_scale=torque_scale,
                heat_energy_spectral_range=E[-1]-E[0],observable_commutator_norm=float(norm_comm),
                paired_window_error=error,paired_reset_heat_error=heat_error,temperatures=o)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():
            compare(v,b[k])
    else:
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=3e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    grp=parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--write",action="store_true")
    grp.add_argument("--check",action="store_true")
    flags=parser.parse_args()
    values=main(read("inputs.json"))
    if flags.write:
        (HERE/"results.json").write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        compare(values,read("results.json"))
        print("2975 genuine central orbital drive, causal holdouts, heat ledger and exact docking check passed.")

