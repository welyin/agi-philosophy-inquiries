"""Replay published heating, pressure-driven Raman and diffraction holdouts."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calculate(data):
    nh = data["NH4I"]
    fe = data["Fe_PC4HH_2"]
    dsc = fe["nitrogen_DSC"]
    v = nh["high_minus_low_specific_volume_m3_per_kg"]
    entropy = nh["heating_transition_entropy_J_per_kg_K"]
    nh_slope = 1e6*v/entropy
    meas_heat, _ = nh["heating_and_cooling_pressure_slopes_K_per_MPa"]
    factor = meas_heat/nh_slope
    dry = fe["authors_volume_over_entropy_at_ambient_K_per_MPa"]
    baseline = fe["ambient_heating_and_cooling_DSC_K"][1]
    oil = fe["oil_Raman"]
    temperature = oil["laser_heated_local_temperature_K"]
    low_p, high_p = oil["pressure_MPa"]
    perr = oil["typical_DAC_pressure_error_MPa"]
    regimes = {}
    for label, slope in [("unit_thermodynamic_law", dry),("NH4I_normalized",factor*dry)]:
        boundary = [baseline + slope*p for p in oil["pressure_MPa"]]
        guard = [baseline + slope*(low_p+perr),baseline + slope*(high_p-perr)]
        phases = ["HS" if temperature > Tc else "LS-1" for Tc in boundary]
        assert phases == oil["measured_assignment"] and guard[0] < temperature < guard[1]
        regimes[label] = {"slope_K_per_MPa":slope, "transition_pressure_MPa":(temperature-baseline)/slope,
                          "nominal_boundary_temperatures_K":boundary,
                          "temperature_interval_preserving_both_assignments_with_DAC_envelope_K":guard,
                          "assignments":phases}
    air = fe["air_synchrotron"]["conversion_window_MPa_by_temperature_K"]
    p0,p1 = air["300"],air["310"]
    differences = [p1[0]-p0[1],p1[1]-p0[0]]
    span=[10/differences[1],10/differences[0]]
    gap = 10-dry*differences[1]
    dry_crossing = [(float(t)-baseline)/dry for t in ["300","310"]]
    low,high = dsc["slope_low_high_K_per_MPa"]
    structural_high = fe["loaded_lattice_over_entropy_at_high_pressure_K_per_MPa"]
    assert min(span)>1 and max(span)<3.37 and gap>7.8
    assert min(span)>dry and min(span)>factor*dry
    assert high>structural_high and low>20*dry
    assert math.isclose(1e6*v/meas_heat,74.30379746835443)
    return {
        "NH4I": {"volume_calorimetry_slope_K_per_MPa":nh_slope, "measured_heating_minus_prediction":meas_heat-nh_slope,
                 "heating_transfer_factor":factor,"entropy_from_volume_and_pressure_slope_J_per_kg_K":1e6*v/meas_heat},
        "Fe_oil":regimes,
        "Fe_gas": {"N2_low_observed_divided_by_dry":low/dry,
                   "N2_low_minus_transferred_K_per_MPa":low-factor*dry,
                   "N2_high_observed_divided_by_loaded_structural":high/structural_high,
                   "implied_ambient_specific_volume_jump_from_published_ratio_m3_per_kg":dry*fe["ambient_transition_entropy_J_per_kg_K"]/1e6,
                   "air_conversion_pressure_separation_MPa":differences,
                   "air_two_temperature_secant_slope_interval_K_per_MPa":span,
                   "dry_with_constant_offset_max_temperature_separation_K":dry*differences[1],
                   "separation_unaccounted_for_K":gap,
                   "endpoint_temperature_discrepancy_needed_each_side_if_symmetric_K":gap/2,
                   "dry_unshifted_conversion_pressures_MPa_by_300_310_K":dry_crossing,
                   "min_observed_to_dry_ratio_even_after_unknown_common_offset":span[0]/dry,
                   "remaining_temperature_disagreement_if_brackets_widened_0p5_MPa_and_each_T_widened_1_K":10-2-dry*(differences[1]+1)}
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    target=HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    elif result!=json.loads(target.read_text(encoding="utf-8")):
        raise SystemExit("Results differ from the offline recomputation")
    print("3012: heat, diffraction and pressure holdouts passed")
