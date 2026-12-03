"""Predict the signed shift of a thermal resonance with the clock that read the same source."""
import argparse
import json
from math import asin, pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
SOURCE = json.loads((HERE / CFG["settled_source"]).read_bytes())
SOURCE_CFG = json.loads((HERE / CFG["source_inputs"]).read_bytes())


def read_source():
    prepared = SOURCE["active"]
    cells, prob = [], []
    for charge in (3, 0, -3):
        (end,) = prepared["ends"][str(charge)]
        j, work, received, ok = end
        assert ok and received == 14
        cells.append((j*j, work, charge))
        prob.append(prepared["heat"][str(charge)])
    states = np.array(cells)
    assert np.all(states.sum(axis=1) == 3)
    assert np.allclose(prob, np.array([125, 315, 64])/504)
    assert not SOURCE["old_n9"]["ends"]["3"][0][-1]
    return states, np.array(prob)


def thermal_transition(detuning, coupling, duration):
    # The actual middle pair trades three mechanical energy cells for three bath cells.
    bare = np.diag([0., detuning])
    contact = np.array([[0., coupling], [coupling, 0.]])
    freq, eigen = np.linalg.eigh(bare+contact)
    state = (eigen*np.exp(-1j*freq*duration)) @ eigen.T[:, 0]
    p = float(abs(state[1])**2)
    bare_energy = float(np.vdot(state, bare @ state).real)
    assert np.isclose(bare_energy, detuning*p)
    assert np.isclose(np.vdot(state, contact @ state).real + bare_energy, 0)
    return p


def shared_test(rates, states, weights):
    t = CFG["ramsey_time_s"]
    source_rates = states @ rates
    relative = source_rates-source_rates[1]
    even = (relative[0]+relative[2])/2
    odd = (relative[0]-relative[2])/2
    inferred = 2*source_rates[0]+source_rates[2]-3*source_rates[1]
    assert np.isclose(inferred, 3*even+odd)
    # In the middle there is a different source configuration from any of the settled cells.
    middle_before = np.array([4, 4, 0])
    middle_after = np.array([1, 4, 3])
    edge = (middle_after-middle_before) @ rates
    assert np.isclose(edge, inferred)
    centres = [-z*edge/2 for z in (1, -1)]
    g = CFG["exchange_matrix_element_in_angular_frequency"]
    num, den = SOURCE_CFG["calibration_angle_pi_units"]
    duration = pi*num/den/g
    curves = []
    for branch, centre in zip((1,-1), centres):
        values = [thermal_transition(d+branch*edge/2,g,duration) for d in (centre,0,-centre)]
        assert np.isclose(values[0],.75)
        assert values[0] > values[1] > values[2]
        curves.append([round(v,10) for v in values])
    fringe = np.dot(weights, np.exp(1j*t*relative))
    average_source = np.exp(1j*t*np.dot(weights,relative))
    # Worst case mixture: arbitrary outcomes on a bounded subset of both trials.
    own, zero, other = curves[0]
    protected_order = [round((own-v)/(1+own-v), 8) for v in (zero, other)]
    loss = CFG["illustrative_bad_trial_fraction"]
    visibility = CFG["illustrative_clean_visibility"]
    phase_error = asin(loss/((1-loss)*visibility))
    clean = visibility*(1-loss)
    tangent = clean*np.cos(phase_error)*np.exp(1j*phase_error)
    assert np.isclose(abs(tangent-clean),loss)
    return {
        "post_source_rate_offsets_plus_zero_minus": relative.tolist(),
        "omega_even_and_odd": [float(even), float(odd)],
        "compensating_scan_centres_clock_plus_minus": [float(v) for v in centres],
        "probe_prepared_heat_transition_on_own_zero_other_centre":curves,
        "clock_first_harmonic_observed_without_sorting": [round(fringe.real,10),round(fringe.imag,10)],
        "clock_visibility_same_source_vs_deterministic_mean": [round(abs(fringe),10),round(abs(average_source),10)],
        "contamination_threshold_preserving_own_over_zero_and_other": protected_order,
        "illustrative_max_ramsey_phase_error_rad": round(phase_error,10)
    }


def local_rectangle():
    # No additive-source or spatial assumption. Entries are independent spectroscopic energies / hbar.
    # Rows correspond to the two true central heat endpoints, columns to the two probe preparations.
    levels = np.array([[.12, .51], [-.23, 1.1]])
    forward = (levels[1,1]-levels[1,0])-(levels[0,1]-levels[0,0])
    backward = (levels[1,1]-levels[0,1])-(levels[1,0]-levels[0,0])
    assert np.isclose(forward,backward)
    return round(forward,10)


def physical_scale():
    model = CFG["physical_scale_example"]
    nu = model["clock_frequency_hz"]
    cell = model["h_SI"]*model["energy_cell_frequency_hz"]
    factor = 2*pi*nu*model["G_SI_scale"]*cell/model["c_SI"]**4
    a,b = model["clock_positions_m"]
    rates = [factor*(1/abs(x-b)-1/abs(x-a)) for x in model["source_positions_m"]]
    separation = 3*(rates[2]-rates[0])
    assert np.isclose(separation/(16*factor),1)
    return {"point_source_double_clock_centre_separation_rad_s":float(f"{abs(separation):.8g}"),
            "one_radian_time_seconds":float(f"{1/abs(separation):.8g}")}


def run():
    states, weights = read_source()
    test = shared_test(np.array(CFG["proxy_clock_rates_per_energy_cell_rad_s"]), states, weights)
    assert np.linalg.matrix_rank(states-states[1]) == 2
    assert np.allclose(test["compensating_scan_centres_clock_plus_minus"], [-.75,.75])
    rate_error = CFG["each_post_clock_rate_error_rad_s"]
    peak_error = CFG["each_peak_centre_error_rad_s"]
    return {"testable_coupled_proxy":test,"arbitrary_central_cell_rectangle":local_rectangle(),
            "worst_case_combined_error_rad_s":round(6*rate_error+2*peak_error,10),
            "weak_static_gravity_example":physical_scale()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    arguments = parser.parse_args()
    results = run()
    if arguments.check:
        assert results == json.loads((HERE / "results.json").read_bytes())
        print("2232 verified registered three-branch source, reciprocal clock and heat peak, and weak-field scale.")
    else:
        print(json.dumps(results,indent=2))
