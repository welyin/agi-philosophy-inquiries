"""Common physical scales and finite observables in a spherical preparation."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def core_time(eta):
    return (eta + math.sin(eta)) / 2


def normalized_echo(c, q):
    b = q * math.sqrt(c)
    return core_time(2 * math.asin(b)) / (2 * b)


def taper_mass():
    # 3*integral x^2 density(x) dx, x=1+t/10, on the taper.
    taper = [1, 0, 0, -10, 15, -6]
    area = [1, Fraction(1, 5), Fraction(1, 100)]
    add = sum(Fraction(a*b, i+j+1) for i, a in enumerate(taper)
              for j, b in enumerate(area))
    return 1 + Fraction(3, 10)*add


def find_gate_seconds(obj):
    if isinstance(obj, dict):
        if "small_coupling_open_example" in obj:
            return [obj["small_coupling_open_example"]["full_time_s"]]
        return [s for v in obj.values() for s in find_gate_seconds(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in find_gate_seconds(v)]
    return []


def compute():
    config = read(HERE / "inputs.json")
    wall = read(HERE / config["wall"])
    units = read(HERE / config["budget"])
    gap = read(HERE / config["thermal"])["physical_gap_GeV"]
    gate_times = find_gate_seconds(read(HERE / config["transfer"]))
    assert len(gate_times) == 1
    gate = gate_times[0]
    k = wall["wall_inverse_length_eV"] * 1e-9
    w = wall["scalar_radial_vev_GeV"]
    gravity = units["planck_energy_GeV"] ** -2
    time_unit = units["hbar_eV_s"] / wall["wall_inverse_length_eV"]
    taper = float(taper_mass())
    q = config["mirror_over_core"]
    dc = config["compactness_tolerance"]
    dh = config["mirror_relative_tolerance"]
    jitter = config["single_echo_normalized_error"]
    ratio_error = config["absolute_error_in_one_curvature_ratio"]
    delta = math.log(3) / 2
    clocks, walls = [], []
    for c in config["compactness"]:
        b = math.sqrt(c)
        eta_in = math.asin(b)
        eta_ret = 2 * math.asin(q*b)
        nominal = normalized_echo(c, q)
        stock_factor = 1.5 * (eta_in-b*math.sqrt(1-c)) / b**3
        lower = (1-dh)*normalized_echo(c+dc, q*(1-dh))-jitter
        upper = (1+dh)*normalized_echo(c-dc, q*(1+dh))+jitter
        for scale in config["core_scales"]:
            core = scale / k
            tcore = scale*time_unit
            echo = 2*q*tcore*nominal
            end = tcore*core_time(eta_in)/b
            ms = c*core/(2*gravity)
            clocks.append(dict(C=c, L=scale, normalized_echo=nominal,
                               bounds=[lower, upper], echo_s=echo, deadline_s=end,
                               spare_after_echo_s=end-echo, gate_fits=gate < end-echo,
                               misner_sharp_GeV=ms, proper_core_rest_GeV=ms*stock_factor,
                               proper_core_rest_in_old_gap_units=ms*stock_factor/gap))
            assert eta_ret < eta_in
            centers = [config["baseline_wall_center_over_core"]]
            if scale == max(config["core_scales"]):
                centers.append(config["near_wall_center_over_core"])
            scalar_mu = (8*math.pi/3)*8**3*gravity*w**2*scale**2 * (
                (2/(3*math.sqrt(3))+20/scale)**2/2+2/27)
            for d in centers:
                xlo, xhi = d-delta/scale, d+delta/scale
                mu = c*taper
                ratio = 3*(2-mu/xlo)/(2-mu/xhi)
                # Each unknown cumulative wall mass lies in [0,scalar_mu].
                er = 3*scalar_mu*(1/xlo+2/xhi)
                binw = config["bin_halfwidth_in_wall_widths"]
                eA = (8*math.pi*gravity*w*w*4/27
                      * (xhi*scale+binw)**2 * binw/(xhi*scale))
                walls.append(dict(C=c,L=scale,center=d,ratio=ratio,
                                  rigorous_absolute_scalar_mass_error=er,
                                  minimum_detectability_threshold_upper_in_A=eA))
    lo, hi = config["compactness"]
    low,high = (next(row for row in clocks if row["C"]==c and row["L"]==1)
                for c in (lo,hi))
    min_L = max(gate/row["spare_after_echo_s"] for row in (low,high))
    d = config["baseline_wall_center_over_core"]
    x = delta/min_L
    # Each baseline ratio is below three; a common upper bound on both deficits.
    no_go_bound = 3*hi*taper*(2*x)/(d*d-x*x)/(2-hi*taper/d)
    max_scalar_correction = max(row["rigorous_absolute_scalar_mass_error"] for row in walls)
    def diff(scale,d):
        values = [row["ratio"] for row in walls if row["L"]==scale and row["center"]==d]
        return abs(values[0]-values[1])
    close = config["near_wall_center_over_core"]
    echo_gap = low["bounds"][0]-high["bounds"][1]
    assert echo_gap > 0.002 and 1 < min_L < 64
    assert no_go_bound + 2*max_scalar_correction < 2*ratio_error
    assert diff(64,close)-2*max_scalar_correction > 2*ratio_error
    band_phase_error=max(max(abs(v-row["normalized_echo"]) for v in row["bounds"])
                         for row in (low,high))*math.pi/(low["normalized_echo"]-high["normalized_echo"])
    # Vary only the recorded hot fraction, holding the proper number of parked
    # carriers fixed in the effective dust. Binding makes Mproper(C) nonlinear.
    housing = read(HERE / config["housing"])
    rest = housing["old_proper_energy_of_housing_and_carriers_excluding_loaded_levels"]
    base = rest/housing["local_old_gap"] + housing["initial_work_level"]
    populations = [row["population"] for row in
                   read(HERE / config["thermal"])["conditional_work_rows"]]
    def proper_measure(c):
        b = math.sqrt(c)
        return 1.5*(math.asin(b)-b*math.sqrt(1-c))/b
    target = proper_measure(hi)*(base+populations[1])/(base+populations[0])
    left,right = lo,hi
    for _ in range(64):
        mid = (left+right)/2
        if proper_measure(mid) < target:
            left = mid
        else:
            right = mid
    changed_c = (left+right)/2
    heat_echo_shift = normalized_echo(changed_c,q)-normalized_echo(hi,q)
    assert 0 < heat_echo_shift < jitter
    refit = read(HERE / config["refit"])
    physical = refit["threshold_rows"]["complex_scalar"]["5.5"]["1e-06"]
    fit_inputs = read(HERE / config["refit_inputs"])
    ratio_y = config["joint_portal_y"]/fit_inputs["scalar_yukawa"]
    refit_time = refit["transfer_seconds"]/ratio_y
    refit_loss = physical["four_slot_extra_error"]*ratio_y
    refit_wilson = physical["Wilson_GeV_minus2"]*ratio_y**2
    assert refit_time < min(row["spare_after_echo_s"] for row in (low,high))
    assert refit_loss < 2.2e-5 and refit_wilson < 1e-58
    # A second inverse calibration using only the echo, the measured mirror
    # allowance, and the known exterior taper. Allow both ends of each error box.
    def invert_echo(value, mirror_factor):
        left, right = 1e-10, 0.9
        assert mirror_factor*normalized_echo(left, q*mirror_factor) >= value
        assert mirror_factor*normalized_echo(right, q*mirror_factor) <= value
        for _ in range(64):
            mid = (left+right)/2
            if mirror_factor*normalized_echo(mid, q*mirror_factor) > value:
                left = mid
            else:
                right = mid
        return (left+right)/2
    weak_max = invert_echo(low["bounds"][0]-jitter, 1+dh)
    strong_min = invert_echo(high["bounds"][1]+jitter, 1-dh)
    def predicted_ratio(c,d,scale):
        return 3*(2-c*taper/(d-delta/scale))/(2-c*taper/(d+delta/scale))
    inverse_gaps = [predicted_ratio(weak_max,d,scale)-predicted_ratio(strong_min,d,scale)
                    for d,scale in [(5,1),(1.5,64)]]
    assert inverse_gaps[0] > 2*ratio_error and inverse_gaps[1] < 2*ratio_error
    # Keep the same aperture, integration time and physical overlap but also
    # require the electronic proton channel to pass its hadronic error box.
    alt = refit["threshold_rows"]["complex_scalar"]["6.5"]["1e-06"]
    certified = read(HERE.parent / "2841" / "independent_results.json")
    boxed = certified["same_endpoint_scalar_f_one_e_minus_six"]["boxed_combined_rate_upper"]
    alt_wilson = alt["Wilson_GeV_minus2"]*ratio_y**2
    alt_rate = (math.sqrt(boxed)+1e34*abs(alt_wilson-alt["Wilson_GeV_minus2"]))**2
    # Directed analytic slack exceeds the rounding of the tiny amplitude change.
    conservative_alt_rate = math.nextafter(alt_rate+1e-12,math.inf)
    neutral_box = certified["scalar_r6p5_f1em6_neutral_hadronic_box_with_portal_upper"]
    neutral_alt_limit = max((math.sqrt(v)+1e34*abs(alt_wilson))**2 for v in neutral_box.values())+1e-12
    assert neutral_alt_limit < 0.0111
    alt_leakage = alt["four_slot_extra_error"]*ratio_y
    assert conservative_alt_rate < 0.959 and alt_leakage < 2.2e-5
    return dict(electron_box_alternative=dict(Mc_GeV=alt["Mc"], gate_s=refit_time,
                loss=alt_leakage, electronic_rate_upper=conservative_alt_rate,
                Wilson_GeV_minus2=alt_wilson, max_other_box_rate=neutral_alt_limit), echo_only_compactness_class_edges=[weak_max,strong_min],
                echo_only_worst_wall_ratio_gaps=inverse_gaps, refit_portal_gate_s=refit_time, refit_portal_loss_bound=refit_loss,
                refit_portal_Wilson_GeV_inverse_square=refit_wilson,
                actual_heat_only_compactness=changed_c,
                actual_heat_only_normalized_echo_shift=heat_echo_shift, taper_factor=taper, gate_s=gate, clocks=clocks, walls=walls,
                normalized_echo_gap_after_errors=echo_gap, protected_minimum_L=min_L,
                protected_baseline_ratio_gap_upper=no_go_bound+2*max_scalar_correction,
                moved_ratio_gap=diff(64,close), baseline_L64_ratio_gap=diff(64,d),
                ramsey_phase_error_rad=band_phase_error,
                conditional_binary_probability_gap=math.cos(band_phase_error),
                tuned_clock_gap_eV_at_L1=math.pi*units["hbar_eV_s"]/(low["echo_s"]-high["echo_s"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=compute()
    saved=HERE/"results.json"
    if args.check or saved.exists():
        assert result==read(saved), "stored values differ"
    else:
        with saved.open("x",encoding="utf-8") as f:
            f.write(json.dumps(result,indent=2)+"\n")
    print("2842: causal echo, proper stock, gate window, wall trace and layout checked")
