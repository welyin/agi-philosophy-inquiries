"""Atomic/cavity SI normalization and the finite standing-wave overlap problem."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def second_moment(points, mean):
    """Extreme distributions with specified normalization and first moment."""
    candidates = []
    for i, j in itertools.combinations(range(len(points)), 2):
        low, high = points[i], points[j]
        if low <= mean <= high:
            high_weight = (mean - low) / (high - low)
            weights = [0.0] * len(points)
            weights[i] = 1 - high_weight
            weights[j] = high_weight
            moment = sum(w * x*x for x, w in zip(points, weights))
            assert math.isclose(sum(w*x for x, w in zip(points, weights)), mean)
            candidates.append((moment, weights))
    if not candidates:
        raise ValueError("requested first moment incompatible with registered support")
    return min(candidates), max(candidates)


def compute(v):
    m, h, c = v["mass_kg"], v["h"], v["c"]
    hbar = h / math.tau
    lam = v["probe_nm"] * 1e-9
    k = math.tau / lam
    volume = math.pi * (v["waist_um"] * 1e-6)**2 * v["length_um"] * 1e-6 / 4
    def g_sq(tau_ns):
        return 3 * c * lam**2 / (8 * math.pi * volume * tau_ns * 1e-9)
    g2 = g_sq(v["tau_ns"])
    def g_mhz(tau_ns):
        return math.sqrt(g_sq(tau_ns)) / math.tau / 1e6
    def zho(f):
        return math.sqrt(hbar / (2*m*math.tau*f))
    b = v["scan2010"]
    lattice = b["trap_nm"]*1e-9
    dk = k - math.tau/lattice
    nb_max = 1/b["thermal_ground_fraction_lower"]-1
    form0 = math.exp(-2*(k*zho(b["mechanical_Hz"]))**2)
    form_min = form0**(1+2*nb_max)
    obs = b["measured_contrast"]
    obs_high = obs + b["reported_digits_halfwidth_for_contrast"]
    # Centered first characteristic function gives a distribution-free rms lower bound.
    width_min = math.sqrt(2*(1-obs_high/form_min))/(2*dk)

    a, d = v["device2012"], v["design"]
    u = g2 / (math.tau * d["detuning_Hz"])
    omega, kappa = [math.tau*f for f in (a["mechanical_Hz"],a["cavity_HWHM_Hz"])]
    gpeak = abs(u) * k * zho(a["mechanical_Hz"]) * math.sqrt(a["N"])
    response = kappa**2/(kappa**2+omega**2)
    power = hbar*omega*2*d["photon_number"]*gpeak**2 / kappa * response
    delta = math.pi*(a["trap_nm"]/v["probe_nm"]-1)
    R = d["calibrated_site_first_moment"]
    e = d["example_halfwidth"]
    cases = {}
    for size, sites in [(3,[1,0]),(4,[1.5,.5]),(5,[2,1,0])]:
        points = [math.cos(2*j*delta) for j in sites]
        lower, upper = second_moment(points, R)
        low_box = second_moment(points, R-e)[0][0]
        high_box = second_moment(points, R+e)[1][0]
        # Independent chord identity for a measured external pair fraction.
        if size == 5:
            c2, c1, _ = points
            for moment, weights in [lower, upper]:
                assert math.isclose(moment, (1+c1)*R-c1+(c2-1)*(c2-c1)*weights[0])
        cases[str(size)] = {"abs_site_index_outer_first":sites,
            "cosine_values":points, "moment_interval_at_R":[lower[0],upper[0]],
            "weights_at_low_and_high":[lower[1],upper[1]],
            "moment_including_calibration_halfwidth":[low_box,high_box],
            "on_axis_point_site_power_interval_W":[power*low_box,power*high_box]}
    return {"standing_mode_volume_m3":volume,
        "peak_g_over_2pi_MHz":g_mhz(v["tau_ns"]),
        "lifetime_only_MHz":[g_mhz(v["tau_ns"]+v["tau_sd_ns"]),g_mhz(v["tau_ns"]-v["tau_sd_ns"])],
        "effective_g_as_peak_ratio_squared":(a["reported_effective_g_MHz"]/g_mhz(v["tau_ns"]))**2,
        "2010":{"beat_um":math.pi/dk*1e6,"site_phase_step_rad":dk*lattice/2,
            "axial_zho_nm":zho(b["mechanical_Hz"])*1e9,"single_well_contrast_box":[form_min,form0],
            "heldout_rounded_contrast":obs,"gap_above_upper_print_rounding":form_min-obs_high,
            "minimum_interwell_rms_nm_if_other_contrast_losses_zero":width_min*1e9},
        "2012":{"dispersive_shift_Hz_on_axis_antinode":u/math.tau,
            "max_gradient_magnitude_Hz_per_nm":abs(u)*k/math.tau*1e-9,
            "max_force_magnitude_N_per_photon":hbar*k*abs(u),
            "max_ensemble_frequency_shift_magnitude_Hz":a["N"]*abs(u)/math.tau,
            "axial_zho_nm":zho(a["mechanical_Hz"])*1e9,
            "bright_peak_g_over_2pi_Hz":gpeak/math.tau,"cavity_filter":response,
            "point_scatterer_max_net_heating_W":power,
            "lattice_phase_step_rad":delta,"site_count_cases":cases}}


def compare(fresh, saved):
    if isinstance(fresh, dict):
        assert fresh.keys() == saved.keys()
        for key in fresh:
            compare(fresh[key], saved[key])
    elif isinstance(fresh, list):
        assert len(fresh) == len(saved)
        for x, y in zip(fresh, saved):
            compare(x, y)
    else:
        assert math.isclose(fresh, saved, rel_tol=3e-12,abs_tol=1e-35), (fresh,saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    answer = compute(values)
    if args.check:
        compare(answer,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        assert 13 < answer["peak_g_over_2pi_MHz"] < 13.2
        assert answer["2010"]["gap_above_upper_print_rounding"] > 0.09
        print("PASS 3721: SI normalization, independent spatial scan, site-moment limits")
    else:
        print(json.dumps(answer,indent=2))
