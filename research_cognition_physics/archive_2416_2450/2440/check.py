"""Endpoint heat on three occupied/unoccupied addresses coupled to the original four spins."""
import argparse
import json
import runpy
from hashlib import sha256
from math import pi, sin, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OCC = np.array([[(word >> i) & 1 for i in range(3)] for word in range(8)])


def bridge(leaves, excluded=None):
    ident, right, left = leaves
    width = len(ident)
    result = np.zeros((8*width,8*width))
    for label,(i,j,action) in enumerate(((0,1,ident),(1,2,right),(2,0,left))):
        if label == excluded:
            continue
        for word in range(8):
            if OCC[word,i] == OCC[word,j]:
                continue
            target = word ^ (1<<i) ^ (1<<j)
            result[target*width:(target+1)*width,word*width:(word+1)*width] += action
    return result


def propagator(matrix, time):
    energy, basis = np.linalg.eigh(matrix)
    return (basis*np.exp(-1j*energy*time)) @ basis.T


def transitions(u, spin):
    launched = np.kron(np.eye(8),spin[:,None])
    outgoing = (u@launched).reshape(8,len(spin),8)
    prob = (abs(outgoing)**2).sum(axis=1)
    assert np.max(abs(prob.sum(axis=0)-1)) < 1e-12
    assert np.max(prob[OCC.sum(axis=1)[:,None]!=OCC.sum(axis=1)]) < 1e-20
    return prob


def flux(prob, weights):
    return OCC.T@(prob-np.eye(8))@weights


def oriented_kernel(time, imag_rp):
    phi = 2*pi/3
    theta = (phi+2*pi*np.arange(3))/3
    amplitudes = [np.mean(np.exp(-2j*time*np.cos(theta)-1j*n*theta)) for n in (1,2)]
    return -imag_rp/sin(phi)*(abs(amplitudes[0])**2-abs(amplitudes[1])**2)


def numbers(value):
    a = np.asarray(value,dtype=float)
    return (a.round(11)+0.0).tolist()


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old = json.loads((HERE/cfg["old_emission"]).read_bytes())
    source = json.loads((HERE/cfg["old_source"]).read_bytes())
    assert source["used_addresses"]==["LLL","LRL","RRL","RLL"]
    assert old["work_after_recapture_split"]==[1,1,1]
    known = runpy.run_path(str(HERE/cfg["old_pulses"]))
    swap, pulse = known["swap"],known["pulse"]
    bare = sum((np.eye(16)-swap(i,j))/2 for i in range(4) for j in range(i+1,4))
    eigen, vec = np.linalg.eigh(bare)
    q = vec[:,np.isclose(eigen,3)]
    full = (np.eye(16),swap(1,2),swap(0,1))
    restrict = tuple(q.T@a@q for a in full)
    data = bridge(restrict)
    embedded = np.kron(np.eye(8),q)
    assert np.max(abs(bridge(full)@embedded-embedded@data)) < 1e-12
    assert np.max(abs(data-data.T))<1e-12
    singlet = np.array([0,1,-1,0])/sqrt(2)
    seed = q.T@np.kron(singlet,singlet)
    by_sign = {}
    single = (OCC.sum(axis=1)==1)/3
    for old_row in old["registered_material_history"]:
        sign = old_row["sign"]
        psi = pulse(restrict[1],sign*pi/4) @ seed
        overlap = np.vdot(psi,restrict[1]@restrict[2]@psi)
        assert abs(overlap-complex(old_row["g_real"],old_row["g_imag"]))<1e-12
        samples = []
        for time in cfg["times_g_t_over_hbar"]:
            u = propagator(data,time)
            prob = transitions(u,psi)
            direct = prob[2,1]-prob[1,2]
            assert abs(direct-oriented_kernel(time,overlap.imag))<1e-12
            column = np.array([-direct,direct,0])
            assert np.max(abs(flux(prob,single)-column/3))<1e-12
            thermal = []
            for p in cfg["independent_Gibbs_occupations"]:
                weights = np.prod(p**OCC*(1-p)**(1-OCC),axis=1)
                got = flux(prob,weights)
                assert np.max(abs(got-p*(1-p)*(1-2*p)*column))<1e-12
                thermal.append({"p":p,"heats_over_gap":numbers(got)})
            first = u @ np.kron(np.eye(8),psi[:,None])
            # For every starting address record the mean contact energy vanishes at both ends.
            assert np.max(abs(np.diag(first.conj().T@data@first)))<1e-12
            for missing in range(3):
                tree = transitions(propagator(bridge(restrict,missing),time),psi)
                assert np.max(abs(flux(tree,single)))<1e-12
            samples.append({"time":time,"p_1_given_0_single":numbers(prob[2,1]),
                            "p_0_given_1_single":numbers(prob[1,2]),
                            "direct_difference":numbers(direct),
                            "all_single_microcanonical_heats":numbers(column/3),
                            "single_challenge_per_all_original_roots":numbers(column[1]/36),
                            "independent_thermal":thermal})
        # Leading cubic coefficient in the analytic expansion, tested in a separate short window.
        early = transitions(propagator(data,0.005),psi)
        assert abs((early[2,1]-early[1,2])/0.005**3-2*overlap.imag)<5e-5
        by_sign[str(sign)] = samples
    return {"round":2440, "same_material_g_imag_for_sign_plus_minus":[-0.75,0.75],
            "source_acceptance_before_heat":"1/12", "source_payments_at_C_and_heat_addresses":[2,1],
            "ratio_one_microcanonical_to_independent_p_one_third":"9/2",
            "ratio_independent_p_one_third_to_one_quarter":"64/81",
            "single_to_hole_endpoint_count_fibers":[3,3],"by_preparation_sign":by_sign}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check or path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    print("2440 primary",sha256(blob).hexdigest()[:12])
