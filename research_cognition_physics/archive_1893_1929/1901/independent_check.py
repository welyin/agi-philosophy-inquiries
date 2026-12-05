"""Resolving or undoing time-order marking using one paid coherent two-level sensor."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def apparatus():
    native = runpy.run_path(str(HERE.parent / "1900" / "check.py"))
    beam = native["beam_matrix"]
    d = beam(1, 0)[:, 0]
    k = beam(3, 0)[:, 0]
    probabilities = np.abs(k) ** 2
    earlier = json.loads((HERE.parent / "../archive_1818_1854/1848" / "results.json").read_bytes())
    middle = probabilities[1:3].sum()
    assert np.isclose(middle, earlier["rows"]["0.5"]["conditional_three_split"])
    for phi_d, phi_k in ((.13, -.19),(-.52, .31),(0,0)):
        for j in range(2):
            for t in range(4):
                element = 1.
                # Product of both spatial-port parities, each over BOTH time bins.
                for nd,nk in ((j,t),(1-j,3-t)):
                    for count,angle,early in ((nd,phi_d,True),(nk,phi_k,False)):
                        u = beam(count,angle)
                        parity = u.conj().T @ np.diag([(-1)**n for n in range(count+1)]) @ u
                        element *= parity[0,count] if early else parity[count,0]
                assert abs(element - np.exp(-1j*(phi_d-3*phi_k))) < 1.e-12
    return np.outer(d,k),float(middle)


def rotation(phase, probability):
    # Basis |bare pointer, work cell> = 00,01,10,11. Total occupation conserved.
    c,s = math.sqrt(1-probability),math.sqrt(probability)
    r = np.eye(4,dtype=complex)
    r[1,1] = r[2,2] = c
    r[2,1] = -1j*np.exp(1j*phase)*s
    r[1,2] = -1j*np.exp(-1j*phase)*s
    energy = np.diag([0,1,1,2])
    np.testing.assert_allclose(r@r.conj().T,np.eye(4),atol=2.e-15)
    np.testing.assert_allclose(r@energy,energy@r,atol=1.e-15)
    return r


def trace_distance(a,b):
    return float(np.abs(np.linalg.eigvalsh(a-b)).sum()/2)


def analyze(spatial, middle, probability, phase):
    empty = np.eye(4,dtype=complex)[:,1]
    waves = np.zeros((2,2,4,4),dtype=complex)
    for order in (0,1):
        for j,k in np.ndindex(2,4):
            out = rotation(order*phase,probability)@empty if k in (1,2) else empty
            waves[order,j,k] = spatial[j,k]*out
    for state in waves:
        assert abs(np.linalg.norm(state)-1) < 1.e-13
    overlaps = np.array([np.vdot(waves[0,:,:,i],waves[1,:,:,i]) for i in (1,2)])
    weights = [np.linalg.norm(waves[0,:,:,i])**2 for i in (1,2)]
    transfer = middle*probability
    predicted = np.array([1-transfer,transfer*np.exp(1j*phase)])
    np.testing.assert_allclose(overlaps,predicted,atol=1.e-13)
    np.testing.assert_allclose(weights,[1-transfer,transfer],atol=1.e-13)
    corrected = overlaps[0] + overlaps[1]*np.exp(-1j*phase)
    assert abs(corrected-1) < 1.e-13
    rho = []
    for state in waves:
        matrix = state.reshape(-1,4)
        rho.append(matrix.T @ matrix.conj())
    dist = trace_distance(*rho)
    assert abs(dist-2*middle*math.sqrt(probability*(1-probability))*abs(math.sin(phase/2))) < 1.e-12
    pointer = [r.reshape(2,2,2,2).trace(axis1=1,axis2=3) for r in rho]
    assert trace_distance(*pointer) < 1.e-13
    # An uncontrolled, orthogonal time tag for the middle partition. The
    # time-swap is read on all material rails but not on that external tag.
    copied_overlap = np.vdot(waves[0,:,[0,3],:],waves[1,:,[0,3],:])
    assert abs(copied_overlap-(1-middle)) < 1.e-13
    coherence = sum(overlaps)
    return {
        "order_coherence_re_im":[float(coherence.real),float(coherence.imag)],
        "energy_flag_zero_one":weights,
        "success_identifying_order_joint_sensor_and_work":(1+dist)/2,
        "success_identifying_order_bare_sensor":.5,
        "old_four_equatorial_settings_S":2*math.sqrt(2)*float(coherence.real),
        "all_flags_used_corrected_S":2*math.sqrt(2)*float(corrected.real),
        "corrected_S_if_third_party_keeps_middle_time":2*math.sqrt(2)*float(copied_overlap.real),
    }


def tidy(value):
    if isinstance(value,dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list):
        return [tidy(v) for v in value]
    if isinstance(value,float):
        return round(float(value),10) if abs(value)>1.e-12 else 0.
    return value


def run():
    spatial,middle = apparatus()
    probability = 2/3
    probes = {name:analyze(spatial,middle,probability,angle)
              for name,angle in (("equal_axes",0),("quarter_turn",math.pi/2),
                                 ("reversed_axis",math.pi))}
    assert abs(probes["reversed_axis"]["old_four_equatorial_settings_S"]) < 1.e-13
    return tidy({
        "conditional_middle_h_k":[0.,middle],
        "excitation_per_selected_middle":probability,
        "mean_old_work_quanta_delivered":middle*probability,
        "conditional_probes":probes,
        "classical_energy_flag_flip_rate_threshold_independent":(1-1/math.sqrt(2))/2,
        "total_fraction_arbitrarily_changed_per_setting_threshold":(math.sqrt(2)-1)/4,
    })


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = json.dumps(run(),ensure_ascii=False,indent=2) + "\n"
    target = HERE/"independent_results.json"
    if args.check:
        if json.loads(target.read_bytes()) != json.loads(data):
            raise SystemExit("Stored results differ")
    else:
        target.write_bytes(data.encode("utf-8"))
    print("1901 paid two-slot phase readout",sha256(data.encode("utf-8")).hexdigest()[:12])
