"""Two physical force interrogations of the calibrated y-strain around a heat contact."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_bytes())


def old_transfer():
    old = runpy.run_path(str(HERE / "../1956/check.py"))
    return old["full_route"](runpy.run_path(str(HERE / "../1935/check.py")))


def heat(gate, a, b, c):
    rho = np.array([1-a-b+c, b-c, a-c, c])
    # Actual contact is monomial, so these populations hold also for coherent inputs.
    initial = np.kron([.25, .75], rho)
    joint = (abs(gate)**2)*initial[None, :]
    counts = [sum(joint[i, j] for i in range(8) for j in range(8)
                  if i % 2 - j % 2 == k) for k in (-1, 0, 1)]
    b_out = joint[1::2, :].sum()
    np.testing.assert_allclose(counts[2]-counts[0], b_out-b)
    return np.array(counts), b_out


def impulse(inertia, omega, sigma, count, nonlinear):
    root = np.diag(np.sqrt(np.arange(1, count)), 1)
    position = sigma*(root+root.T)
    vals, vecs = np.linalg.eigh(position)
    # Remove the constant gap by a calibrated local phase convention.
    potential = (2*np.sqrt(1+(1+vals)**-2)-2*math.sqrt(2)
                 if nonlinear else -math.sqrt(2)*vals)
    energy = np.diag(omega*(np.arange(count)+.5))
    val_e, vec_e = np.linalg.eigh(energy+(vecs*potential)@vecs.T)
    high = (vec_e*np.exp(-1j*math.pi/omega*val_e))@vec_e.T
    low = np.diag(np.exp(-1j*math.pi*(np.arange(count)+.5)))
    rays = {}
    for i in range(2):
        for f in range(2):
            state = (low, high)[f] @ (low, high)[i][:, 0]
            np.testing.assert_allclose(np.vdot(state,state),1.,atol=1e-12)
            rays[i, f] = state
    d = 2*math.sqrt(2)/(inertia*omega**2)
    means = [np.vdot(v, position@v).real/d for v in rays.values()]
    energies = [np.vdot(v,energy@v).real-omega/2 for v in rays.values()]
    flags_overlap = abs(np.vdot(rays[0, 1],rays[1, 1]))
    return np.array(means+energies+[flags_overlap])


def round_numeric(val):
    if isinstance(val,dict):
        return {k:round_numeric(v) for k,v in val.items()}
    if isinstance(val,(np.ndarray,list)):
        return [round_numeric(v) for v in val]
    return round(float(val),10) or 0.


def calculate():
    kg = load("../../archive_1855_1892/1865/results.json")
    old = load("../../archive_1855_1892/1882/inputs.json")
    inertia = old["generalized_inertia_each_axis"]
    force = math.sqrt(2)
    separation = 2
    omega = (2*math.sqrt(2)*force/(math.sqrt(inertia)*separation))**(2/3)
    sigma = 1/math.sqrt(2*inertia*omega)
    shift = 2*force/(inertia*omega**2)
    assert abs(shift/sigma-separation)<1e-12
    instrument = old_transfer()
    raw, final_b = heat(instrument,2/7,1/4,1/14)
    contrast, other_final = heat(instrument,2/7,3/8,29/112)
    np.testing.assert_allclose(final_b,other_final)
    gaussian_error = (.5*math.erfc(separation/2/math.sqrt(2)))*(1+raw[1])
    visibility = math.exp(-separation**2/8)
    cost = omega*separation**2/4
    bounds = (2*math.pi/omega)*2.5*math.sqrt(shift**4+6*shift**2*sigma**2+3*sigma**4)
    upper_gap_tol = kg["detuned"]["maximum_residual_for_99pct_peak_KG"] if (
        "maximum_residual_for_99pct_peak_KG" in kg["detuned"]) else kg["detuned"]["maximum_residual_detuning_for_99pct_peak_KG"]
    y_energy = 2*math.sqrt(2)
    def length_at(energy):
        return 1/math.sqrt((energy/2)**2-1)-1
    near = length_at(y_energy-upper_gap_tol)-length_at(y_energy+upper_gap_tol)
    linear = impulse(inertia,omega,sigma,40,False)
    exact32 = impulse(inertia,omega,sigma,32,True)
    exact64 = impulse(inertia,omega,sigma,64,True)
    np.testing.assert_allclose(exact32,exact64,atol=2e-11,rtol=0)
    np.testing.assert_allclose(linear[:4],[0,1,-1,0],atol=5e-12)
    np.testing.assert_allclose(linear[4:],[0,cost,cost,0,visibility],atol=5e-12)
    return round_numeric(dict(
        local_clock_gap_KG=kg["retuned"]["proper_gaps_a_b_KG"][1],
        strain_x_B=kg["retuned"]["b_strain"],
        old_probability_final_B=final_b,
        old_heat_probabilities_loss_zero_gain=raw,
        competition_final_B=other_final,
        competition_heat_probabilities_loss_zero_gain=contrast,
        old_and_competing_net_in_local_gap=[raw[2]-raw[0],contrast[2]-contrast[0]],
        force_KG=force,inertia=inertia,omega=omega,pointer_ground_sigma=sigma,
        shift_per_quantum=shift,two_local_halfperiods=2*math.pi/omega,
        classifier_raw_error=gaussian_error,coherence_ratio=visibility,
        mean_pointer_recoil_energy_KG=cost*(raw[0]+raw[2]),
        mean_raw_heat_gain_B_KG=(raw[2]-raw[0])*kg["retuned"]["proper_gaps_a_b_KG"][1],
        marked_partner_fidelity_given_final_hot_flag=(1-2*(1-visibility)*6*5/11**2),
        duhamel_probability_allowance_with_global_5_bound=bounds,
        old_narrow_gap_tol=upper_gap_tol,probability_near_resonance_ceiling=near/(math.sqrt(2*math.pi)*sigma),
        finite_oscillator_true_KG_endpoint_mean_by_00_01_10_11_over_shift=exact64[:4],
        finite_oscillator_true_KG_endpoint_recoil_by_00_01_10_11=exact64[4:8],
        finite_oscillator_true_KG_visibility=exact64[-1],
    ))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    wire=(json.dumps(calculate(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        assert wire==dest.read_bytes(),"Independent result changed"
    else:
        dest.write_bytes(wire)
    print("1961 independent verified",hashlib.sha256(wire).hexdigest()[:12])
