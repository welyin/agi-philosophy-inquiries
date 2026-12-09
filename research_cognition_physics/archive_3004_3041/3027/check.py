"""Recompute redshift, tensor-rank holdouts and mechanical work units offline."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Reading:
    centre: float
    lower: float
    upper: float

    @classmethod
    def printed(cls, pair):
        centre, width = pair
        return cls(centre, centre - width, centre + width)

    def times(self, factor):
        assert factor > 0
        return Reading(self.centre * factor, self.lower * factor, self.upper * factor)

    def plus(self, other):
        return Reading(self.centre + other.centre, self.lower + other.lower, self.upper + other.upper)

    def minus(self, other):
        return Reading(self.centre - other.centre, self.lower - other.upper, self.upper - other.lower)

    def product(self, other):
        assert min(self.lower, other.lower) > 0
        return Reading(self.centre * other.centre, self.lower * other.lower, self.upper * other.upper)

    def ratio(self, other):
        assert min(self.lower, other.lower) > 0
        return Reading(self.centre / other.centre, self.lower / other.upper, self.upper / other.lower)

    def export(self):
        return [self.centre, self.lower, self.upper]


def calculate(data):
    crystal = data["fujishiro_1988"]
    water = data["grasset_2001"]
    fibre = data["sinclair_2004"]
    slope_factor = 1.0e7 / data["r1_zero_nm"] ** 2
    basal_nm = Reading.printed(crystal["r1_basal_nm_per_GPa"])
    axial_nm = Reading.printed(crystal["r1_axial_nm_per_GPa"])
    basal1, axial1 = basal_nm.times(slope_factor), axial_nm.times(slope_factor)
    r1_trace_nm = basal_nm.times(2).plus(axial_nm)
    nacl = Reading.printed([1, 0]).ratio(Reading.printed(data["piermarini_1975"]["kbar_per_angstrom"]))
    p1, p2 = (Reading.printed(water[key]) for key in ("r1_hydro_cm_per_GPa", "r2_hydro_cm_per_GPa"))
    ratio = p2.ratio(p1)
    predicted_c2 = axial1.product(ratio)
    modulus = Reading.printed(fibre["axial_young_GPa"])
    strain_shift = Reading.printed(fibre["r2_axial_cm_per_strain"])
    measured_c2 = strain_shift.ratio(modulus)
    predicted_strain_shift = predicted_c2.product(modulus)

    reconstructed_a2 = p2.minus(measured_c2).times(0.5)
    a2_1988 = Reading.printed(crystal["r2_basal_cm_per_GPa"])
    c2_1988 = Reading.printed(crystal["r2_axial_cm_per_GPa"])
    trace2_1988 = a2_1988.times(2).plus(c2_1988)
    gain1 = p1.ratio(r1_trace_nm.times(slope_factor))
    gain2 = p2.ratio(trace2_1988)
    a_he, m_he, c_he = data["he_clarke_1995"]["r2_a_m_c_reported_cm_per_GPa"]

    # A positive determinant is a rank certificate in the two measured load directions.
    first_term = p1.product(measured_c2)
    second_term = p2.product(axial1)
    determinant = first_term.minus(second_term)
    physical = data["conjugate_example"]
    j_per_inverse_cm = physical["planck_J_s"] * physical["light_m_per_s"] * 100
    force_factor = j_per_inverse_cm / physical["gauge_length_m"]

    assert r1_trace_nm.lower <= nacl.upper and nacl.lower <= r1_trace_nm.upper
    assert measured_c2.lower > predicted_c2.upper and strain_shift.lower > predicted_strain_shift.upper
    assert determinant.lower > 0
    assert reconstructed_a2.lower > a2_1988.upper and gain2.lower > gain1.upper
    assert reconstructed_a2.lower < (a_he + m_he) / 2 < reconstructed_a2.upper
    assert measured_c2.lower < c_he < measured_c2.upper
    return {
        "row_order": ["centre", "lower_corner", "upper_corner"],
        "R1_trace_nm_per_GPa": {
            "two_cut_prediction": r1_trace_nm.export(),
            "independent_NaCl": nacl.export(),
            "crystal_minus_NaCl": r1_trace_nm.minus(nacl).export(),
        },
        "rank_one": {
            "hydro_ratio_2_to_1": ratio.export(),
            "R1_basal_cm_inv_per_GPa": basal1.export(),
            "R1_axial_cm_inv_per_GPa": axial1.export(),
            "R2_axial_prediction_cm_inv_per_GPa": predicted_c2.export(),
            "R2_axial_fibre_cm_inv_per_GPa": measured_c2.export(),
            "R2_fibre_minus_prediction_cm_inv_per_GPa": measured_c2.minus(predicted_c2).export(),
            "R2_axial_prediction_cm_inv_per_strain": predicted_strain_shift.export(),
            "R2_axial_observed_cm_inv_per_strain": strain_shift.export(),
            "R2_observed_minus_predicted_cm_inv_per_strain": strain_shift.minus(predicted_strain_shift).export(),
            "determinant_cm_inv_squared_per_GPa_squared": determinant.export(),
        },
        "two_direction_test": {
            "R2_basal_prediction_cm_inv_per_GPa": reconstructed_a2.export(),
            "R2_basal_1988_tabulated": a2_1988.export(),
            "R2_axial_1988_tabulated": c2_1988.export(),
            "axial_1988_minus_rank_one_same_clamp": c2_1988.minus(predicted_c2).export(),
            "basal_prediction_minus_1988": reconstructed_a2.minus(a2_1988).export(),
            "R2_basal_mean_1995": (a_he + m_he) / 2,
            "R2_axial_1995": c_he,
            "R2_hydro_from_1988": trace2_1988.export(),
            "common_gain_needed_1988_to_water_R1": gain1.export(),
            "common_gain_needed_1988_to_water_R2": gain2.export(),
        },
        "conditional_work_derivatives": {
            "R1_R2_hydro_transition_energy_pressure_derivative_angstrom_cubed": [
                -j_per_inverse_cm * value.centre * 1.0e21 for value in (p1, p2)
            ],
            "R2_restoring_force_magnitude_N_one_excitation_one_mm_if_reversible": strain_shift.times(force_factor).export(),
            "rank_one_restoring_force_magnitude_N_same_model": predicted_strain_shift.times(force_factor).export(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    results = calculate(data)
    output = HERE / "results.json"
    if args.write:
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    elif results != json.loads(output.read_text(encoding="utf-8")):
        raise SystemExit("3027 persisted results differ")
    print("3027 passed")


if __name__ == "__main__":
    main()
