"""Two genuine arrivals on one pair of mobile rotors; exact conserved-momentum blocks."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
K = np.array([-1, 0, 1])
PHI = np.eye(3).reshape(9) / np.sqrt(3)
P = np.outer(PHI, PHI)
BONDS = np.kron(P, np.eye(3)) + np.kron(np.eye(3), P)
TAU = 3*np.pi/2


@lru_cache(maxsize=None)
def pulse_block(m, r):
    # A change of frame removes the explicit angle: m = n - k_A is conserved.
    kinetic = np.repeat((m+K)**2, 9)
    h = r*np.diag(kinetic) - BONDS
    vals, basis = np.linalg.eigh(h)
    return (basis*np.exp(-1j*TAU*vals)) @ basis.conj().T


def pulse_isometry(address, ns, r):
    """Output amplitudes V[n',a,b,c;n]; allowed output n' differs by at most two."""
    modes = np.arange(ns[0]-2, ns[-1]+3)
    v = np.zeros((len(modes),3,3,3,len(ns)), dtype=complex)
    for i, number in enumerate(ns):
        for src, amp in enumerate(address):
            if amp == 0:
                continue
            m = number - K[src]
            inp = np.kron(np.eye(3)[src], PHI)
            end = (pulse_block(int(m), r) @ inp).reshape(3,3,3)
            for a in range(3):
                out = m + K[a] - modes[0]
                v[out,a,:,:,i] += amp * end[a]
    flat = v.reshape(-1,len(ns))
    np.testing.assert_allclose(flat.conj().T @ flat, np.eye(len(ns)), atol=1e-12)
    return modes, v


def run(first, r, waiting, dephased=False):
    ns = np.arange(-1,2)
    rotor = np.array([.5, 1/np.sqrt(2), .5])
    rho = np.outer(rotor,rotor)
    if dephased:
        rho = np.diag(np.diag(rho))
    ns, v = pulse_isometry(np.eye(3)[first+1], ns, r)
    after = np.einsum("nabci,ij,labcj->nl",v,rho,v.conj(),optimize=True)
    prob = np.diag(after).real
    tilt = np.exp(-1j*waiting*ns**2)
    waited = tilt[:,None]*after*tilt.conj()[None,:]
    modes, w = pulse_isometry(np.array([0,1,1])/np.sqrt(2),ns,r)
    out = np.einsum("nabcj,jk,nabdk->cd",w,waited,w.conj(),optimize=True)
    rotor_out = np.einsum("nabcj,jk,nabck->n",w,waited,w.conj(),optimize=True).real
    assert abs(np.trace(out)-1) < 1e-12 and abs(sum(rotor_out)-1) < 1e-12
    yplus = .5 + out[1,2].imag  # Binary port: unbiased assignment for the unused third address.
    ep = prob @ ns**2
    return dict(first_mean_n=prob@ns, first_mean_n2=ep,
                first_energy_distribution=[sum(prob[ns**2==k*k]) for k in range(4)],
                reader_probability=yplus, reader_unused_address=out[0,0].real,
                first_work_in_rotor_energy_units=ep-.5,
                second_work_in_rotor_energy_units=rotor_out@modes**2-ep)


def calculate():
    src = json.loads((HERE / "inputs.json").read_bytes())
    parent = json.loads((HERE.parent / "2070/results.json").read_bytes())
    assert parent["dimension"] == 3 and abs(parent["ideal_scaled_duration"]-TAU)<1e-10
    assert src["address_indices"] == K.tolist() and src["largest_initial_rotor_mode"] == 1
    r, alpha = src["rotor_energy_over_gap"], math.pi*src["wait_angle_over_pi"]
    all_rows = {}
    for model, ratio, delay, dephased in (
            ("impulse_with_finite_free_drift",0,alpha,False),
            ("mobile_at_all_times",r,alpha,False),
            ("same_energy_dephased_preparation",r,alpha,True),
            ("zero_wait_mobile",r,0,False)):
        neg, pos = [run(a,ratio,delay,dephased) for a in (-1,1)]
        np.testing.assert_allclose(neg["first_energy_distribution"],pos["first_energy_distribution"],atol=1e-12)
        assert abs(neg["first_mean_n"]+pos["first_mean_n"])<1e-12
        all_rows[model] = {"minus":neg, "plus":pos,
                           "minus_plus_reader_contrast":neg["reader_probability"]-pos["reader_probability"]}
    ideal=all_rows["impulse_with_finite_free_drift"]["minus_plus_reader_contrast"]
    exact=all_rows["mobile_at_all_times"]["minus_plus_reader_contrast"]
    err=2*TAU*r*(9+25)
    assert abs(ideal-1/(2*np.sqrt(2)))<1e-12 and abs(exact-ideal)<err
    assert abs(all_rows["same_energy_dephased_preparation"]["minus_plus_reader_contrast"])<1e-12
    assert all_rows["mobile_at_all_times"]["minus"]["first_mean_n"]>.99
    freq=src["gap_hz_example"]
    return {"visits":all_rows, "two_rate_kinetic_error_bound":err,
            "lower_contrast_given_kinetic_bound":ideal-err,
            "pulse_duration_seconds_at_example_gap":TAU/(2*np.pi*freq),
            "free_wait_seconds_at_example_gap":alpha/(2*np.pi*freq*r)}


def stable(obj):
    if isinstance(obj, dict):
        return {k:stable(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    v = round(float(obj),10)
    return v if v else 0.0


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=stable(calculate())
    target=HERE / "results.json"
    if args.check:
        assert result==json.loads(target.read_bytes())
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
