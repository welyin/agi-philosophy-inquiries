"""Cross-predict sublattice spectral weight and a two-temperature tunnelling holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def gap_mev(field, speed, hbar, charge):
    return speed * math.sqrt(2 * charge * hbar * abs(field)) * 1000 / charge


def level_zero(field, strain, copies):
    """Fluxes in a common orbital unit. In the thermodynamic limit weights are densities."""
    counts = [0.0, 0.0]
    for valley in (-1, 1):
        effective = field + valley * strain
        if effective:
            on_a = valley * effective < 0
            counts[0 if on_a else 1] += copies * abs(effective)
    return counts


def spectrum(field, strain, copies):
    """Each dictionary key is (signed level, |effective flux|); level zero has common energy."""
    result = {}
    for valley in (-1, 1):
        strength = abs(field + valley * strain)
        if not strength:
            raise ValueError("A zero-field valley needs its separate continuum spectrum.")
        for level in range(-3, 4):
            key = (level, strength if level else 0)
            result[key] = result.get(key, 0) + copies * strength
    return result


def fraction_a_difference(counts):
    return (counts[0] - counts[1]) / sum(counts)


def fermi(energy, temperature):
    return 1 / (1 + math.exp(energy / temperature))


def rounded(values):
    if isinstance(values, dict):
        return {k: rounded(v) for k, v in values.items()}
    if isinstance(values, list):
        return [rounded(v) for v in values]
    if isinstance(values, float):
        return round(values, 10)
    return values


def calculate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    measurement = data["same_2015_position"]
    design = data["design"]
    constants = data["constants_SI"]
    field = measurement["test_external_T"]
    strain = measurement["zero_field_estimate_T"]
    uncertainty = measurement["zero_field_printed_error_T"]
    speed = measurement["filled_branch_speed_m_per_s"]
    speed_err = measurement["filled_branch_speed_printed_error_m_per_s"]
    charge = constants["elementary_charge"]
    hbar = constants["Planck"] / (2 * math.pi)

    def gaps(b, v):
        return [gap_mev(field + s * b, v, hbar, charge) for s in (-1, 1)]

    d_small, d_large = gaps(strain, speed)
    d_zero = gap_mev(strain, speed, hbar, charge)
    unsigned = 2 * d_zero**2 / (d_small**2 + d_large**2)
    polarization = fraction_a_difference(level_zero(field, strain, 2))
    assert math.isclose(unsigned, -polarization)
    field_sweep_prediction = measurement["field_sweep_estimate_T"] / field
    sweep_halfwidth = measurement["field_sweep_printed_error_T"] / field
    split_corners = []
    for b in (strain - uncertainty, strain + uncertainty):
        for v in (speed - speed_err, speed + speed_err):
            low, high = gaps(b, v)
            split_corners.append(high - low)
    flux_quantum = constants["Planck"] / charge
    min_p = (strain - uncertainty) / field
    eta = design["total_spectral_weight_error_fraction"]
    axial_lower = (min_p - eta) / (1 + eta)
    ordinary_upper = eta / (1 - eta)
    assert axial_lower > ordinary_upper
    geometry_test = []
    b_int = design["torus_strain_flux"]
    # Two equally weighted ordinary field samples, each with two valleys.
    for b_ext in design["torus_external_fluxes"]:
        axial = spectrum(b_ext, b_int, 2)
        domain1 = spectrum(b_ext + b_int, 0, 1)
        domain2 = spectrum(b_ext - b_int, 0, 1)
        mixture = {k: domain1.get(k, 0) + domain2.get(k, 0) for k in set(domain1) | set(domain2)}
        assert axial == mixture
        axial_counts = level_zero(b_ext, b_int, 2)
        domain_counts = [sum(x) for x in zip(level_zero(b_ext+b_int, 0, 1), level_zero(b_ext-b_int, 0, 1))]
        assert math.isclose(fraction_a_difference(axial_counts), -b_int/max(abs(b_ext), b_int))
        assert fraction_a_difference(domain_counts) == 0
        geometry_test.append({"external": b_ext, "axial_AB": axial_counts, "ordinary_AB": domain_counts,
                              "unresolved_spectra_identical": True})
    hot = design["hot_to_cold_temperature"]
    offset = math.log(design["detuning_log_factor"])
    transport = []
    for detuning in (-offset, offset):
        diff = fermi(detuning, hot) - fermi(detuning, 1)
        weights = [(1 + polarization)/2, (1 - polarization)/2]
        flow = [w * diff for w in weights]
        heat = [detuning * n for n in flow]
        assert math.isclose(fraction_a_difference(heat), polarization)
        transport.append({"detuning_over_kBTc": detuning, "particle_flow_over_common_rate": flow,
                          "heat_over_common_rate_kBTc": heat, "total_heat_over_common_rate_kBTc":sum(heat)})
    for index in (0, 1):
        assert math.isclose(transport[0]["particle_flow_over_common_rate"][index],
                            -transport[1]["particle_flow_over_common_rate"][index])
    assert math.isclose(transport[0]["total_heat_over_common_rate_kBTc"], transport[1]["total_heat_over_common_rate_kBTc"])
    other = data["different_2020_ripple"]
    return rounded({"round":2607, "2015_4T_predictions":{
        "abs_AB_polarization_from_zero_field":unsigned,"printed_input_interval":[min_p,(strain+uncertainty)/field],
        "from_field_sweep_and_printed_halfwidth":[field_sweep_prediction,sweep_halfwidth],
        "n_minus1_gaps_from_dirac_meV":[d_small,d_large],"predicted_split_meV":d_large-d_small,
        "split_rectangular_input_range_meV":[min(split_corners),max(split_corners)],
        "zero_field_gap_meV":d_zero,"abs_zero_sublattice_weight_difference_per_um2":4*strain/flux_quantum*1e-12,
        "zero_weight_sum_per_um2":4*field/flux_quantum*1e-12,
        "magnetic_lengths_nm":[1e9*math.sqrt(hbar/(charge*abs(field+s*strain))) for s in (-1,1)]},
        "finite_weight_error":{"fraction":eta,"min_axial_absolute_p":axial_lower,"max_ordinary_absolute_p":ordinary_upper,
                               "sufficient_error_fraction_upper":min_p/(2+min_p)},
        "unresolved_ordinary_mixture_tests":geometry_test,"proposed_two_temperature_port":transport,
        "different_2020_sample":{"number_of_spectra_in_map":other["map_side_spectra"]**2,
                   "double_Zeeman_correction_at_11T_meV":2*other["effective_g_approx"]*constants["Bohr_magneton_meV_per_T"]*other["map_external_T"]}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate()
    path = HERE / "results.json"
    payload = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != results:
            raise SystemExit("2607 stored results differ")
    else:
        path.write_text(payload, encoding="utf-8")
    print("2607", hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
