"""Transport an arbitrary logical qutrit on two adjacent calibrated bond energies."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bond_maps(u, v):
    d = len(u)
    lmap = np.kron(np.eye(d), v.T.reshape(-1,1)/np.sqrt(d))
    rmap = np.kron(u.reshape(-1,1)/np.sqrt(d), np.eye(d))
    return lmap,rmap


def evolved(lmap, rmap, left, right, time):
    # The generator below is -H; units HBAR=1.
    vals, vecs = np.linalg.eigh(left*rmap@rmap.conj().T + right*lmap@lmap.conj().T)
    return (vecs*np.exp(1j*vals*time)) @ (vecs.conj().T@lmap)


def measure_cell(u,v,threshold):
    lmap,rmap=bond_maps(u,v)
    w = v@u.conj().T
    d = len(w)
    assert np.linalg.norm(rmap.conj().T@lmap-w/d,2) < threshold
    time=d*math.pi/2
    final=evolved(lmap,rmap,1,1,time)
    assert np.linalg.norm(final-1j*np.exp(1j*time)*rmap@w,2) < threshold
    return rmap.conj().T@final / (1j*np.exp(1j*time))


def check_two_hot_relays(tol):
    d=3
    eye=np.eye(d,dtype=complex)
    omega=np.exp(2j*math.pi/d)
    labels=np.arange(d)
    bases=[eye]
    for a in range(d):
        phases=a*labels[:,None]**2+np.outer(labels,labels)
        bases.append(omega**phases/math.sqrt(d))
    projectors=[np.outer(v,v.conj()) for basis in bases for v in basis.T]
    weight=25/49
    for i in range(d):
        for j in range(d):
            entry=np.outer(eye[i],eye[j])
            erased=np.trace(entry)*eye/d
            reread=sum(np.trace(proj@entry)*proj for proj in projectors)/4
            # Equality on a complete operator basis includes all external partners.
            expected=(5/14)**2*entry+(1-(5/14)**2)*erased
            assert np.linalg.norm(weight*reread+(1-weight)*erased-expected)<tol
    assert 3/7>1/3
    return round((10/147)**2,12)

def calculate():
    config=json.loads((HERE/"inputs.json").read_bytes())
    d=config["dimension"]
    tol=config["precision_for_isometry_norm"]
    eye=np.eye(d,dtype=complex)
    cycle=np.roll(eye,1,axis=0)
    turn=np.diag(np.exp(1j*math.pi*config["phase_step_radians_over_pi"]*np.array([0,1,-1])))
    # Scramble the common intermediate material reference as a genuinely complex unitary.
    sites=np.arange(d)
    common=np.exp(2j*math.pi*np.outer(sites,sites)/d)/math.sqrt(d)
    product=eye.copy()
    for matrix in (cycle,turn,cycle.conj().T,turn.conj().T):
        passed=measure_cell(common,matrix@common,tol)
        product=passed@product
    return_probability=float(abs(np.trace(product)/d)**2)
    assert abs(return_probability-5/9)<tol
    lmap,rmap=bond_maps(common,turn@common)
    g_left,g_right=config["detuned_couplings"]
    split=math.sqrt((g_left-g_right)**2+4*g_left*g_right/d**2)
    final=evolved(lmap,rmap,g_left,g_right,math.pi/split)
    amplitudes=np.linalg.svd(rmap.conj().T@final,compute_uv=False)
    expected=((g_left+g_right)/(d*split))**2
    assert np.max(abs(amplitudes**2-expected))<tol
    for phase in (0.4,2*math.pi/3):
        other,_=bond_maps(common,np.exp(1j*phase)*turn@common)
        assert np.linalg.norm(other@other.conj().T-lmap@lmap.conj().T,2)<tol
    two_flags=check_two_hot_relays(tol)
    return dict(dimension=d,ideal_scaled_duration=d*math.pi/2,
                equal_bonds_partner_preserving_transfer=1,
                detuned_best_projected_delivery=round(expected,12),
                loop_partner_singlet_probability=round(return_probability,12),
                trivial_loop_partner_singlet_probability=1,
                two_independent_hot_relays_measure_prepare_fraction=round(25/49,12),
                probability_of_two_prequalified_cold_to_hot_flags=two_flags,
                energy_in_excited_partner_sector_in_gap_units=round(1-return_probability,12))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    target=HERE/"results.json"
    result=calculate()
    if args.check:
        assert json.loads(target.read_bytes())==result
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
