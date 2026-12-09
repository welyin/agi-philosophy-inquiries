"""Stein 2051 B. Compare an orbital mass to the angular scale of a moving lens."""
import argparse
import json
import math
from pathlib import Path


def major_image_shift(beta, theta_squared):
    return 2 * theta_squared / (math.sqrt(beta**2 + 4 * theta_squared) + beta)


def numbers():
    # IAU nominal solar mass parameter in SI, exact AU, exact c.
    mas_per_rad = 180 * 3600 * 1000 / math.pi
    kappa = 4 * 1.3271244e20 / (299792458**2 * 149597870700) * mas_per_rad
    mass, mass_low, mass_high = 0.605, 0.544, 0.710
    lens_parallax, lens_width = 181.24380, 0.06382
    source_parallax = 0.5  # Sahu et al. photometric distance, about 2 kpc
    measured_theta, theta_width = 31.53, 1.20
    relative = lens_parallax - source_parallax
    theta_squared = kappa * mass * relative
    # Bracket only the published mass and parallax marginals. Hold source fixed.
    lower = kappa * mass_low * (relative - lens_width)
    upper = kappa * mass_high * (relative + lens_width)
    results = {}
    for epoch, beta in zip(("E1", "E6", "E7", "E8"), (943, 462, 1478, 3897)):
        shift = major_image_shift(beta, theta_squared)
        assert math.isclose(shift * (beta + shift), theta_squared)
        results[epoch] = {
            "unlensed_separation_mas": beta,
            "orbit_predicted_major_shift_mas": shift,
            "orbit_box_major_shift_mas": [
                major_image_shift(beta, lower), major_image_shift(beta, upper)],
            "optical_fit_major_shift_mas": major_image_shift(beta, measured_theta**2),
            "pure_conformal_shift_mas": 0.,
        }
    return {
        "kappa_mas_per_msun": kappa, "design_source_parallax_mas": source_parallax,
        "gaia_prior_lens_parallax_mas": lens_parallax, "mass_msun": mass,
        "predicted_ring_scale_mas": math.sqrt(theta_squared),
        "predicted_ring_scale_box_mas": [math.sqrt(lower), math.sqrt(upper)],
        "optical_four_epoch_fit_scale_mas": measured_theta,
        "light_to_orbit_amplitude": measured_theta**2 / theta_squared,
        "amplitude_box_conditional_source": [
            (measured_theta-theta_width)**2/upper,
            (measured_theta+theta_width)**2/lower],
        "amplitude_change_if_source_1_mas_fraction":
            relative / (lens_parallax - 1.) - 1,
        "E6_projected_impact_au": 462 / lens_parallax,
        "approximation_E6_minor_to_major_flux":
            ((math.hypot(462, 2*math.sqrt(theta_squared))-462) /
             (math.hypot(462, 2*math.sqrt(theta_squared))+462))**2,
        "epochs": results,
    }


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return float(format(value, ".10g"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    result = rounded(numbers())
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3127 independent OK")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
