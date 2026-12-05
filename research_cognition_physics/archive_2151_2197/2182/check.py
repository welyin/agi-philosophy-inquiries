"""Near-frequency force cross-check and an all-ready phase-tagged control trial."""
import argparse
import cmath
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def point_ratio(geometry):
    """Leading quadrupole and hexapole in Ross eqs. (2),(3); GMm cancels."""
    radius_q = geometry["quadrupole_radius_m"]
    radius_h = geometry["hexapole_radius_m"]
    distance = geometry["horizontal_distance_m"]
    angle = math.radians(geometry["rotor_azimuth_deg"])
    zeta = 1 + (geometry["vertical_offset_m"]/distance)**2
    rotation = cmath.exp(-2j*angle)
    quad = (4.5*radius_q**2/distance**4/zeta**2.5
            * abs(5/(6*zeta)-2/3 + 5/(6*zeta)*rotation))
    hexa = (7.5*radius_h**3/distance**5/zeta**3.5
            * abs(7/(8*zeta)-3/4 + 7/(8*zeta)*rotation))
    return hexa/quad


def ready_page(options, force):
    hot = Fraction(*options["ready_hot_fraction"])
    step = Fraction(*options["conditional_payment_per_visit"])
    p = hot*(1-(1-step)**options["visits"])
    cases = {"registered": p, "independent_replay": p*p,
             "minimum_joint_ones": max(0, 2*p-1)}
    calculations = {}
    for name, joint_ones in cases.items():
        joint = [1-2*p+joint_ones, p-joint_ones, p-joint_ones, joint_ones]
        b_mean = sum(joint[2:])
        normalized_mean = sum(prob*(-1)**(i % 2) for i, prob in enumerate(joint))
        cov = sum(prob*(i//2-b_mean)*(-1)**(i % 2) for i, prob in enumerate(joint))
        error = joint[1]+joint[2]
        assert sum(joint) == 1 and min(joint) >= 0
        assert error == 2*p*(1-p)+cov and normalized_mean == 1-2*p
        calculations[name] = {"P_00_01_10_11": [float(x) for x in joint],
                              "mean_in_units_of_force": float(normalized_mean),
                              "cov_in_units_of_force": float(cov),
                              "cov_pN_using_table_II": float(cov)*force,
                              "different_record_rate": float(error)}
    phase_error = math.radians(options["phase_error_degrees_example"])
    # For all entries independently perturbed by at most this rotor angle.
    normalized_cov_bias = 2*p*(1-p)*(1-math.cos(3*phase_error))
    return {"p_paid": float(p), "all_ready_examples": calculations,
            "worst_projected_cov_bias_pN_for_example_phase_error":
                float(normalized_cov_bias)*force}


def compute(data):
    runs = data["table_IV"]
    separation, i, j = min((abs(a[1]-b[4]), i, j) for i, a in enumerate(runs)
                           for j, b in enumerate(runs) if i != j and a[2] is not None)
    fit, test = runs[i], runs[j]
    (quad, dq), (hexa, dh) = data["table_II_pN"]["multipole"]
    ratio = hexa/quad
    predicted = fit[2]*ratio*data["relative_gain_assumption"]
    assert data["relative_gain_assumption"] == 1 and (i, j) == (2, 1)
    components = [test[6], fit[3]*ratio, predicted*dq/quad, predicted*dh/hexa]
    rectangle = [(fit[2]-fit[3])*(hexa-dh)/(quad+dq),
                 (fit[2]+fit[3])*(hexa+dh)/(quad-dq)]
    geo = data["table_I"]
    orbital_inertia = geo["insert_kg"]*(2*geo["quadrupole_radius_m"]**2
                                         + 3*geo["hexapole_radius_m"]**2)
    def displacement_m(force_pN, freq_hz):
        return force_pN*1e-12/(geo["mirror_kg"]*(math.tau*freq_hz)**2)
    assert rectangle[0] < predicted < rectangle[1] and 0.46 < point_ratio(geo) < 0.48
    return {"holdout": {"drive_Hz_train_test": [fit[0],test[0]],
                        "mirror_Hz_train_test": [fit[1],test[4]],
                        "freq_separation_Hz": separation, "table_II_force_ratio": ratio,
                        "point_expansion_force_ratio_central_metrology": point_ratio(geo),
                        "shared_gain": fit[2]/quad, "predicted_force_pN": predicted,
                        "observed_force_pN": test[5], "residual_pN": test[5]-predicted,
                        "relative_gain_implied_by_holdout": test[5]/predicted,
                        "linear_std_uncorrelated_example_pN": math.hypot(*components),
                        "linear_std_arbitrary_correlations_upper_pN": sum(components),
                        "conditional_box_prediction_pN": rectangle,
                        "test_one_printed_width_pN": [test[5]-test[6],test[5]+test[6]],
                        "predicted_free_mass_displacement_ratio": ratio*(fit[1]/test[4])**2,
                        "free_mass_m_train_predicted_test_observed_test": [
                            displacement_m(fit[2],fit[1]),
                            displacement_m(predicted,test[4]),
                            displacement_m(test[5],test[4])]},
            "five_insert_orbital_inertia_kg_m2": orbital_inertia,
            "stored_orbital_kinetic_energy_J_train_test": [
                0.5*orbital_inertia*(math.tau*run[0])**2 for run in [fit,test]],
            "phase_test": ready_page(data["proposed"], hexa)}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return float(format(value, ".12g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = clean(compute(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    target = HERE/"results.json"
    payload = json.dumps(result, indent=2)+"\n"
    if checking:
        if result != json.loads(target.read_text(encoding="utf8")):
            raise SystemExit("results.json differs")
        print("2182 OK", hashlib.sha256(payload.encode()).hexdigest()[:12])
    else:
        target.write_text(payload, encoding="utf8")
