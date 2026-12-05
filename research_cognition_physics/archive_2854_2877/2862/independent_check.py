"""Sparse CAR implementation of the charged event and the protected spin code."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NU, ELECTRON = 48, 49


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def orb(rail, flavor, spin, color):
    return 12*rail + 6*flavor + 3*spin + color


def hop(bits, old, new):
    assert bits & (1 << old) and not bits & (1 << new)
    sign = (bits & ((1 << old)-1)).bit_count()
    bits ^= 1 << old
    sign += (bits & ((1 << new)-1)).bit_count()
    return bits | (1 << new), (-1)**sign


def encoding(word, spectator_spin, lepton):
    state = {}
    for col in itertools.permutations(range(3)):
        parity = sum(a > b for i,a in enumerate(col) for b in col[i+1:])
        for spin in (0, 1):
            spins = (spin, 1-spin, spectator_spin)
            bits = 1 << lepton
            for j,(f,s,c) in enumerate(zip(word,spins,col)):
                bits |= 1 << orb(j, f, s, c)
            state[bits] = (-1)**(parity+spin) / math.sqrt(12)
    return state


def label(bits, j):
    mask = (bits >> (12*j)) & 4095
    assert mask.bit_count() == 1
    return 12*j + mask.bit_length()-1


def reorder(bits):
    amplitude = 1
    for i,j in [(0,3),(1,0),(3,1)]:
        source = label(bits, i)
        bits, sign = hop(bits, source, 12*j + source%12)
        amplitude *= sign
    return bits, amplitude


def spin23(bits):
    mode2,mode3 = label(bits,1),label(bits,2)
    s2,s3 = mode2%6//3, mode3%6//3
    if s2 != s3:
        bits ^= 1 << mode2 | 1 << mode3
        bits |= 1 << (mode2+3*(s3-s2)) | 1 << (mode3+3*(s2-s3))
    return bits


def subchannel(eta, protect):
    accepted = [encoding([1,0,1], spin, ELECTRON) for spin in (0,1)]
    post = []
    for spin in (0,1):
        state = {}
        for bits, amp in encoding([0,1,0], spin, NU).items():
            bits, sgn = reorder(bits)
            if protect:
                bits = spin23(bits)
            target = label(bits,2)
            assert target%12 < 6
            branches = [(bits, 1.)]
            if target%6 < 3:
                charged, sf = hop(bits, target, target+6)
                charged, sl = hop(charged, NU, ELECTRON)
                branches = [(bits,math.cos(2*eta)), (charged,-1j*sf*sl*math.sin(2*eta))]
            for out, weight in branches:
                if protect:
                    out = spin23(out)
                state[out] = state.get(out,0.) + sgn*amp*weight
        post.append(state)
    keys = sorted(set().union(*post))
    matrix = np.array([[col.get(row,0) for col in post] for row in keys],dtype=complex)
    assert np.linalg.norm(matrix.conj().T@matrix-np.eye(2)) < 4e-15
    for row in keys:
        # Net charge in thirds and total fermion number of the modeled subsystem.
        charges = [(-1,2)[label(row,i)%12//6] for i in range(3)]
        assert row.bit_count()==4 and sum(charges)-3*((row >> ELECTRON)&1)==0
        assert (row >> 36) & 4095 == 0
    e_rows = np.array([bool(row & 1 << ELECTRON) for row in keys])
    embed = np.array([[col.get(row,0) for col in accepted] for row in keys])
    k = embed.T@matrix
    with_e = matrix[e_rows]
    yes = k.conj().T@k
    rejected_e = with_e.conj().T@with_e-yes
    scale = math.sin(2*eta)**2
    target = np.eye(2)/4 if protect else np.diag([1.,0.])
    assert np.linalg.norm(yes/scale-target)<2e-14
    assert np.linalg.norm(rejected_e/scale-(np.eye(2)/4 if protect else 0))<2e-14
    bell_f = float(abs(np.trace(k))**2/(2*yes.trace().real))
    return {"flag_rates_per_spin":np.diag(yes).real.tolist(),
            "tagged_rejected_per_spin":np.diag(rejected_e).real.clip(0).tolist(),
            "conditional_Bell_fidelity":bell_f}


def flight_rates(strength):
    prior = HERE.parent / "../archive_2824_2842/2825"
    old = load(prior / "inputs.json")
    raw = load(prior / old["points"])
    points = raw["same_two_tensor_mixed_type_I_and_II"] | raw["at_identical_signed_CP_and_identical_charged_and_oscillation_inputs"]
    row = points["delta_minus70"]
    _, A13, s12sq, s23sq = row["low_ratio_A13_solar_atmospheric"]
    s13sq = A13/(2*(1 + math.sqrt(1-A13)))
    s12,s23,s13 = map(math.sqrt,[s12sq,s23sq,s13sq])
    c12,c23,c13 = map(math.sqrt,[1-s12sq,1-s23sq,1-s13sq])
    z = np.exp(1j*math.radians(row["low"]["delta_deg"]))
    # Only legs that the apparatus uses, rather than a three-flavor output array.
    electron = np.array([c12*c13,s12*c13,s13/z])
    muon = np.array([-s12*c23-c12*s23*s13*z,c12*c23-s12*s23*s13*z,s23*c13])
    m = np.array(row["low"]["masses_eV"])
    p = load(prior/old["instrument"])["central_momentum_eV"]
    dm = load(prior/old["original_targets"])["targets"]["dm31_eV2"]
    delta = (m-m[0])*(m+m[0]) / (np.hypot(p,m)+np.hypot(p,m[0]))
    out = {}
    for times in old["flight_multipliers"]:
        prob = abs(np.sum(electron*muon.conj()*np.expm1(-1j*delta*(times*2*math.pi*p/dm))))**2
        out[str(times)] = {"flavor_probability":float(prob), "protected_event":float(prob*strength)}
    return out


def run():
    cfg = load(HERE/"inputs.json")
    v = load(HERE/cfg["weak_scale"])["vev_from_same_weak_scale_GeV"]
    eta = cfg["integrated_packet_overlap_GeV2"]*load(HERE/cfg["charged_vertex"])["Vud"]/(2*v**2)
    out = {}
    for name,angle in [("physical",eta),("large_angle_unitarity_check",.23)]:
        out[name] = {("protected" if flag else "bare"):subchannel(angle,flag) for flag in (True,False)}
    out["flights"] = flight_rates(out["physical"]["protected"]["flag_rates_per_spin"][0])
    out["flight_ratio"] = out["flights"]["17"]["protected_event"]/out["flights"]["1"]["protected_event"]
    return out


def compare(actual,saved):
    if isinstance(actual,dict):
        return actual.keys()==saved.keys() and all(compare(v,saved[k]) for k,v in actual.items())
    if isinstance(actual,list):
        return len(actual)==len(saved) and all(compare(x,y) for x,y in zip(actual,saved))
    return math.isclose(actual,saved,rel_tol=1e-12,abs_tol=5e-31)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    f = HERE/"independent_results.json"
    if args.write:
        f.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    if args.check or not args.write:
        assert compare(result,load(f))
    print("2862 sparse Fock, full branches, fitted flavor flights passed")
