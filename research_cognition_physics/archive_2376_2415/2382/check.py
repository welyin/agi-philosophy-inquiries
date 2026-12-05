"""One-sided shear impulse, wave energy, and two-band holdout on published Fe scales."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def gamma_amplitude(order, angular_frequency):
    # Time and angular frequency use the mean stress-response time for units.
    return (1+1j*angular_frequency/order)**(-order)


def relative_energy(order):
    return order*math.factorial(2*order-2)/(2**(2*order-1)*math.factorial(order-1)**2)


def discarded_impulse(order, time):
    argument = order*time
    return math.exp(-argument)*sum(argument**i/math.factorial(i) for i in range(order))


def verify_by_integration(order, omega):
    # Resolve the near-zero lobe and integrate the tail out to 60 mean times.
    nodes, weights = np.polynomial.legendre.leggauss(80)
    times = np.concatenate([(nodes+1)*(end-begin)/2+begin for begin, end in [(0,4),(4,20),(20,60)]])
    weights = np.concatenate([weights*(end-begin)/2 for begin, end in [(0,4),(4,20),(20,60)]])
    profile = order**order/math.factorial(order-1)*times**(order-1)*np.exp(-order*times)
    assert abs(weights@profile-1) < 3e-13 and abs(weights@(times*profile)-1) < 3e-13
    assert abs(weights@(profile**2)-relative_energy(order)) < 3e-13
    assert abs(weights@(np.exp(-1j*omega*times)*profile)-gamma_amplitude(order, omega)) < 3e-13


def rounded(sequence):
    return [round(float(x), 10) for x in sequence]


def calculate(data):
    source = data["source_numbers"]
    design = data["proposed_holdout"]
    qs = np.array(source["qz_centres_in_Fe_RLU_sorted"])
    lattice = source["Fe_lattice_constant_A"]*1e-10
    central, width = source["magnetic_difference_transverse_m_s_text"]
    orders = design["source_shapes_positive_gamma_orders"]
    scale = design["assumed_common_source_mean_fs"]*1e-15
    window = design["suggested_one_surface_window_ps"]*1e-12
    sets = []
    for speed in [central-width, central, central+width]:
        frequencies = speed*qs/lattice
        angular = 2*math.pi*frequencies*scale
        expected = {}
        for order in orders:
            amplitudes = [abs(gamma_amplitude(order, value)) for value in angular]
            verify_by_integration(order, angular[-1])
            expected[str(order)] = round(amplitudes[-1]/amplitudes[0], 10)
        sets.append({"speed_m_s": speed, "frequency_THz": rounded(frequencies/1e12),
                     "source_high_to_low_abs_amplitude_ratio_by_order": expected})
    upper_one = sets[0]["source_high_to_low_abs_amplitude_ratio_by_order"]["1"]
    lower_three = sets[-1]["source_high_to_low_abs_amplitude_ratio_by_order"]["3"]
    gain_error = (lower_three-upper_one)/(lower_three+upper_one)
    energy_ratio = relative_energy(3)/relative_energy(1)
    assert np.isclose(energy_ratio,9/8, atol=1e-14, rtol=0)
    # Compact examples: positive Fourier modulation, same known support and impulse.
    t = (np.arange(1000)+.5)/1000
    pulses = np.vstack([np.ones_like(t), 1+.8*np.cos(2*math.pi*t)])
    assert np.allclose(np.mean(pulses, axis=1), 1)
    np.testing.assert_allclose(np.mean(pulses**2, axis=1), [1,1.32])
    return {"round":2382, "transfer_fraction_of_spin_angular_momentum_model_estimate":
            round(source["simulated_relative_magnetic_loss_to_lattice_bestfit"]/
                  source["photoexcited_MOKE_relative_demagnetisation"],10),
            "fit_fluence_absorbed_by_Fe_J_m2": rounded(10*np.array(source["Fe_modelled_absorbed_optical_fluence_mJ_cm2"])),
            "ideal_one_iron_layer_transit_ps_at_central_speed": round(source["Fe_thickness_nm"]*1e3/central,10),
            "two_compact_positive_profiles_same_I_and_T_energy_over_lower_bound": [1,1.32],
            "three_pole_energy_over_one_pole_same_I_and_mean": energy_ratio,
            "source_energy_in_units_I2_over_Z_times_mean": [relative_energy(order) for order in orders],
            "narrowband_holdout":sets,
            "largest_symmetric_relative_cross_gain_error_for_disjoint_speed_boxes":round(gain_error,10),
            "window_missing_impulse_upper_for_either_Fourier_amplitude_in_units_of_I":
            {str(order):format(discarded_impulse(order,window/scale),".9g") for order in orders},
            "raw_condition":"Fourier ratios concern traction after de-embedding, not raw diffraction intensity."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    raw = (json.dumps(calculate(data), indent=2, allow_nan=False)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != raw:
            raise SystemExit("Stored and recomputed results differ")
    else:
        with path.open("xb") as dest:
            dest.write(raw)
    print("2382 PASS " + hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
