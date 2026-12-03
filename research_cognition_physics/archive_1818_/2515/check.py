"""Endpoint covariance, energy centroid and partner return on a massive translation orbit."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
config = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
old = json.loads((HERE.parent/"2506/independent_results.json").read_text(encoding="utf8"))
old_probs = old["conditional_flip_probabilities_resonant_detuned"][config["time_window"]]
probs = dict(zip((4, 3), old_probs))
mass = config["rest_energy_over_Delta"]
sigma = config["rapidity_sigma"]
L, D = config["receiver_arm"], config["battery_arm"]


def rounded(x):
    return float(f"{x:.10g}")


def readout(gap, t):
    # Only the transition probability of the once-calibrated rest gate enters Choi overlap.
    prob = probs[gap]
    u0 = np.array([[np.sqrt(1-prob), 1j*np.sqrt(prob)],
                   [1j*np.sqrt(prob), np.sqrt(1-prob)]], dtype=complex)
    d = np.array([0., 4*L+(gap-4)*t*D])
    delta = d[1]-d[0]
    eta = np.linspace(-9*sigma, 9*sigma, config["grid_points"])
    weight = np.exp(-eta**2/(2*sigma**2))
    weight /= weight.sum()
    p = mass*np.sinh(eta)
    energy = np.hypot(mass,p)
    phase = np.exp(1j*eta[:, None]*d[None, :])
    unitary = phase[:,:,None] * u0[None,:,:] * phase[:,None,:].conj()
    # Independent finite differences on the momentum axis test the boost commutator.
    dv_dp = np.gradient(unitary,p,axis=0,edge_order=2)
    comm = 1j*energy[:,None,None]*dv_dp + (d[:,None]-d[None,:])*unitary
    assert np.max(np.abs(comm[2:-2])) < 1e-5
    fidelity = float(np.dot(weight, abs(np.einsum("ij,nij->n", u0.conj(),unitary)/2)**2))
    chi = lambda k: math.exp(-k*k*sigma*sigma/2)
    formula = (1-prob)**2+2*prob*(1-prob)*chi(delta)+prob*prob*(1+chi(2*delta))/2
    assert 0 <= fidelity <= 1+1e-12 and abs(formula-fidelity)<1e-12
    # Wavefunction density for the fixed physical marker is normalized in dp, not d(rapidity).
    wave = np.exp(-eta**2/(4*sigma**2)) / np.sqrt(energy)
    delta_p = np.gradient(p)
    wave /= np.sqrt(np.dot(delta_p, abs(wave)**2))
    final = wave*np.exp(1j*delta*eta)
    first = lambda psi: float(np.dot(delta_p, (psi.conj()*1j*np.gradient(psi,p)).real))
    observed_shift = first(final)-first(wave)
    predicted_shift = -delta*float(np.dot(weight, 1/energy))
    assert abs(observed_shift-predicted_shift)<2e-6
    return {"transition_probability":prob, "dipole_difference":rounded(delta),
            "same_input_target_choi_fidelity":rounded(formula),
            "marker_shift_after_a_flip":rounded(predicted_shift),
            "fixed_marker_derivative_verified":True, "boost_commutator_verified":True}


def main():
    cases = {f"gap{h}_battery{'plus' if t==1 else 'minus'}":readout(h,t)
             for h in (4,3) for t in (1,-1)}
    assert cases["gap3_batteryplus"]["same_input_target_choi_fidelity"] == 1
    assert cases["gap3_batteryminus"]["same_input_target_choi_fidelity"] < 0.9
    assert cases["gap4_batteryplus"] == cases["gap4_batteryminus"]
    out = {"cases":cases, "old_reference":2506,
           "balanced_arm_ratio":4,"conclusions":"fixed material marker, collinear single massive shell"}
    raw = json.dumps(out,indent=2) + "\n"
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    if parser.parse_args().check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf8")) == out
        print("2515 "+hashlib.sha256(raw.encode()).hexdigest()[:12])
    else:
        (HERE/"results.json").write_text(raw,encoding="utf8")


if __name__=="__main__":
    main()
