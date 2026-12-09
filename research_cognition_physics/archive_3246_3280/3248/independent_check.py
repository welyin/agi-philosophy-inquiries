"""Three-ion magnetic-gradient clock test. No fitted pair coupling enters the first route."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
E = 1.602176634e-19
AMU = 1.6605390666e-27
MU_B = 9.2740100657e-24
KE = 8.98755179e9
PAIRS = [(0, 1), (1, 2), (0, 2)]


def predict(bare_gradient, trap_hz):
    mass = 171 * AMU
    omega = math.tau * trap_hz
    spacing = (5 * KE * E**2 / (4*mass*omega**2))**(1/3)
    z = spacing * np.array([-1.0, 0.0, 1.0])
    bz = 3.4e-4 + bare_gradient*z
    field = np.hypot(bz, 6.2e-5)
    gradients = bare_gradient*bz/field
    d_energy_dz = MU_B*gradients
    stiffness = np.eye(3) * mass * omega**2
    for i,j in PAIRS:
        axis = np.eye(3)[i] - np.eye(3)[j]
        stiffness += 2*KE*E**2/abs(z[i]-z[j])**3 * np.outer(axis,axis)
    compliance = np.linalg.inv(stiffness)
    assert np.allclose(np.linalg.eigvalsh(stiffness)/(mass*omega**2), [1,3,29/5])
    assert np.isclose(compliance[0,2]/compliance[0,1], 17/24)
    motion = -compliance*d_energy_dz[None, :]
    assert np.allclose(mass*omega**2*motion.sum(axis=0)/d_energy_dz, -1)
    j_hz = [compliance[i,j]*d_energy_dz[i]*d_energy_dz[j]/(2*H) for i,j in PAIRS]
    assert np.isclose(d_energy_dz[2]*motion[2,0]/H, -2*j_hz[2])
    return {"spacing_um":spacing*1e6, "gradient_T_per_m":gradients.tolist(),
            "adjacent_clock_steps_MHz":(np.diff(field)*MU_B/H/1e6).tolist(),
            "state_flip_force_N":(-d_energy_dz).tolist(),
            "flip_site_1_displacements_nm":(motion[:,0]*1e9).tolist(),
            "J_Hz_pairs_12_23_13":j_hz,
            "phase_at_11ms_ends_rad":2*math.tau*j_hz[2]*0.011}


def calculate():
    result = predict(19, 123500)
    observed, widths = np.array([32,33,18]), np.array([4,3,2])
    j = np.array(result["J_Hz_pairs_12_23_13"])
    alternatives = np.array([predict(b,t)["J_Hz_pairs_12_23_13"]
                             for b in [18.9,19.0,19.1] for t in [123300,123500,123700]])
    weights = result["gradient_T_per_m"]
    ratios = np.array([weights[2]/weights[0], 17/24*weights[2]/weights[1]])
    return {"round":3248, "independent_apparatus":result,
            "one_sigma_widths_as_quoted_Hz":widths.tolist(), "measured_J_Hz":observed.tolist(),
            "model_minus_data_over_readout_width":((j-observed)/widths).tolist(),
            "two_input_sampling_min_Hz":alternatives.min(axis=0).tolist(),
            "two_input_sampling_max_Hz":alternatives.max(axis=0).tolist(),
            "calibrate_on_measured_J12_predict_23_13_Hz":(ratios*observed[0]).tolist(),
            "from_J12_readout_width_only_Hz":(ratios*widths[0]).tolist(),
            "phase_reported_rad":3.1, "phase_reported_width_rad":0.2,
            "phase_using_measured_J13_rad":2*math.tau*observed[2]*.011}


def clean(v):
    if isinstance(v, dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(format(v, ".10g"))
    return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    destination = HERE/"independent_results.json"
    results = clean(calculate())
    if args.check:
        assert results == json.loads(destination.read_text(encoding="utf8"))
        print("3248 independent OK")
    else:
        destination.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
