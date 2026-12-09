"""Scattering ports of two individually addressable loads on a finite rail."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MID = 2
G1, G2, DOCK = range(3)


def load_dock(path):
    spec = importlib.util.spec_from_file_location("stationary_dock", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unitary(h, time):
    eigen, basis = np.linalg.eigh(h)
    return (basis * np.exp(-1j * time * eigen)) @ basis.conj().T


def real_rail():
    m = np.arange(-2, 2)
    arms = np.sqrt((2-m)*(3+m))/2
    return np.diag(arms, 1) + np.diag(arms, -1)


def rail_work(psi, states, rail):
    value = 0.
    for (a, b), grid in zip(states, psi):
        if a != DOCK:
            value += np.vdot(grid, rail @ grid).real
        if b != DOCK:
            value += np.vdot(grid, grid @ rail.T).real
    return float(value)


def fly(psi, states, diag, rail, time):
    u, eye = unitary(rail, time), np.eye(5)
    out = np.empty_like(psi)
    for i, (a, b) in enumerate(states):
        ua = eye if a == DOCK else u
        ub = eye if b == DOCK else u
        out[i] = np.exp(-1j*diag[i]*time) * ua @ psi[i] @ ub.T
    return out


def optical_pulse(incoming, states, h, duration):
    out = np.zeros_like(incoming)
    elastic = {}
    off_work = 0.
    for ix in range(5):
        for iy in range(5):
            permitted = [i for i,(a,b) in enumerate(states)
                         if (ix == MID or a == G1) and (iy == MID or b == G1)]
            block = h[np.ix_(permitted, permitted)]
            start = states.index((G1,G1))
            local = permitted.index(start)
            transfer = unitary(block, duration)
            vals = transfer @ incoming[permitted, ix, iy]
            out[permitted, ix, iy] = vals
            off_work -= np.vdot(vals,(block-np.diag(np.diag(block))) @ vals).real
            elastic[ix == MID, iy == MID] = transfer[local,local]
    return out, elastic, float(off_work)


def complex_parts(z):
    return [float(z.real), float(z.imag)]


def port_coherence(grid):
    # Each analyzer moves its two endpoint rails together by local transfers.
    # The coefficient at (1,-1) uses all launches, including other ports.
    phases = 2*math.pi*np.arange(3)/3
    coefficient = 0j
    p00 = None
    for x in phases:
        for y in phases:
            aa = np.array([1, np.exp(-1j*x)])/math.sqrt(2)
            bb = np.array([1, np.exp(-1j*y)])/math.sqrt(2)
            probability = abs(aa @ grid[np.ix_([0,4],[0,4])] @ bb)**2
            coefficient += probability*np.exp(-1j*(x-y))*4/9
            if x == 0 and y == 0:
                p00 = probability
    z = grid[0,4]*grid[4,0].conjugate()
    assert abs(z-coefficient) < 1e-13
    return dict(dark_times_mirror_conjugate=complex_parts(z), both_plus_phase_zero=float(p00))


def experiment(old_dock, old, layout, experiment, duration, control):
    states, h, partners, energies = old_dock.build(2,layout,old)
    rail, diag = real_rail(), np.diag(h)
    initial_index, both_two = states.index((G1,G1)), states.index((G2,G2))
    left, right = np.eye(5,dtype=complex)[0], np.eye(5,dtype=complex)[-1]
    right_packet = right.copy()
    phase = experiment["phase_over_pi"]
    if phase is not None:
        right_packet[3] = np.exp(1j*math.pi*phase)
        right_packet /= math.sqrt(2)
    position = np.diag(np.arange(-2,3))
    velocity = 1j*(rail@position-position@rail)
    v0 = float(np.vdot(right_packet, velocity@right_packet).real)
    assert abs(v0-(0 if phase is None else np.sin(math.pi*phase))) < 2e-14
    before = np.zeros((len(states),5,5),complex)
    before[initial_index] = np.outer(left, right_packet)
    t1 = math.pi*experiment["first_flight_over_pi"]
    t2 = math.pi-t1
    u, v = unitary(rail,t1), unitary(rail,t2)
    assert np.max(abs(v@u-np.eye(5)[::-1])) < 6e-15
    incoming = fly(before, states, diag, rail, t1)
    mass = float(abs(incoming[initial_index,MID,MID])**2)
    after, elastic, work = optical_pulse(incoming, states, h, duration)
    final = fly(after, states, diag, rail, t2)
    prob = abs(final)**2
    assert abs(prob.sum()-1) < 1e-14
    if (DOCK,DOCK) in states:
        doub = prob[states.index((DOCK,DOCK))].sum()
    else:
        doub = 0.
    assert abs(doub-mass*control["double_park_probability"]) < 1e-14
    damp = elastic[True,True]-elastic[True,False]-elastic[False,True]+elastic[False,False]
    dark_formula = (u@left)[MID]*(u@right_packet)[MID]*v[0,MID]*v[4,MID]*damp
    dark_formula *= np.exp(-1j*diag[initial_index]*(t1+t2))
    dark_amp = final[initial_index,0,4]
    assert abs(dark_amp-dark_formula)<1e-14
    all_two = float(prob[both_two].sum())
    end_factor = 2*abs(v[0,MID]*v[4,MID])**2
    both_ends = float(prob[both_two,0,4]+prob[both_two,4,0])
    assert abs(all_two-mass*control["double_g2_probability"]) < 1e-14
    assert abs(both_ends-all_two*end_factor)<1e-14
    weights = prob.sum(axis=(1,2))
    ledger = weights @ (energies-energies[initial_index])
    switches = [rail_work(before,states,rail), -rail_work(incoming,states,rail),
                0., work, rail_work(after,states,rail), -rail_work(final,states,rail)]
    assert abs(sum(switches)-sum(ledger))<2e-13
    q = 2*math.pi*old["mode"]/old["length"]
    dp = float(weights @ (partners[:,3]-partners[initial_index,3]))
    dp_light = q*float(weights @ (partners[:,0]-partners[:,1]
                            -(partners[initial_index,0]-partners[initial_index,1])))
    assert abs(dp+dp_light)<1e-13
    return dict(incidence_velocity=v0, both_present_at_contact=mass,
                shared_four_photon=all_two, split_endpoints_and_two_g2=both_ends,
                double_park=float(doub), same_initial_sides_both_g1=float(abs(dark_amp)**2),
                mirror_endpoints_both_g1=float(prob[initial_index,4,0]),
                double_dark_kernel=complex_parts(damp), tomography=port_coherence(final[initial_index]),
                six_switch_work=switches, bare_energy_changes=ledger.tolist(),
                support_momentum_change=dp, field_momentum_change=dp_light,
                outgoing_endpoint_pair_factor=float(end_factor))


def calculate(inp):
    dock = load_dock(HERE/inp["docking_program"])
    single = json.loads((HERE/inp["single_cargo_material"]).read_bytes())
    control = json.loads((HERE/inp["two_cargo_control"]).read_bytes())
    both = {}
    for e in inp["incoming"]:
        both[e["name"]] = {name: experiment(dock,single,name,e,inp["exposure"],c)
                           for name,c in control["layouts"].items()}
    # Duhamel for two independent flights; input phase and one-cargo rail
    # errors are in state-vector and operator norm, respectively.
    norm_rail = 2
    angle = inp["flight_angle_error_each"]
    mark = inp["calibrated_single_flight_generator_norm_error"]
    single_vector_error = math.pi*mark+2*angle*(norm_rail+mark)
    family_stat = math.sqrt(math.log(2*inp["number_of_counted_probabilities_for_sampling"]
                    /inp["family_failure"])/(2*inp["independent_launches_per_setting"]))
    sampled = inp["number_readout_and_preparation_bias"]+family_stat
    contact_error = 2*(inp["exposure"]*control["generator_error_bound"]
        +0.0001*(max(l["norm"] for l in control["layouts"].values())+control["generator_error_bound"]))
    # Squared probability varies by at most the trace distance, in turn
    # bounded by the *normalized* input state-vector distance. Factor two
    # below also covers two tagged independent flights conservatively.
    leakage = 2*inp["exposure"]*inp["unintended_contact_leak_norm"]
    general = contact_error+4*single_vector_error+inp["packet_phase_error"]+sampled+leakage
    for e in inp["incoming"]:
        t = math.pi*e["first_flight_over_pi"]
        incoming_error = 2*(t*mark+(norm_rail+mark)*angle)
        if e["phase_over_pi"] is not None:
            incoming_error += inp["packet_phase_error"]
        outgoing_error = 4*((math.pi-t)*mark+(norm_rail+mark)*angle)
        for name,row in both[e["name"]].items():
            mass = row["both_present_at_contact"]
            dm = (2*math.sqrt(mass)+incoming_error)*incoming_error
            core_error = (mass+dm)*contact_error+control["layouts"][name]["double_g2_probability"]*dm
            base = row["shared_four_photon"]
            k = row["outgoing_endpoint_pair_factor"]
            row["four_photon_halfwidth"] = core_error+sampled+leakage
            row["split_ends_halfwidth"] = k*core_error+(base+core_error)*outgoing_error+sampled+leakage
    rows = list(both["opposite_ends"].values())
    for key,err in [("shared_four_photon","four_photon_halfwidth"),
                    ("split_endpoints_and_two_g2","split_ends_halfwidth")]:
        for l,r in zip(rows,rows[1:]):
            assert r[key]-l[key]>r[err]+l[err]
    return dict(settings=both,sampling_halfwidth=family_stat, probability_general_halfwidth=general,
                docking_probability_error_pre_readout=contact_error,
                rail_error_one_cargo_both_flights=single_vector_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args = parser.parse_args()
    inp = json.loads((HERE/"inputs.json").read_bytes())
    values = calculate(inp)
    path = HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        load_dock(HERE/inp["docking_program"]).compare(values,json.loads(path.read_bytes()))
        print("2939: three finite-rail scattering layouts and independent incoming packets verified")
