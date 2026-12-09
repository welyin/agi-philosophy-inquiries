"""Two-time kernel for a weak transfer carried by an internal Gaussian shear support."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def read_old(name):
    return json.loads((PROJECT / name).read_text(encoding="utf-8-sig"))


def even_gaussian_moment(mean, sigma, order):
    """Raw even moment used only in the quadrature error upper bound."""
    return sum(
        math.comb(order, j)*mean**(order-j)*sigma**j
        * math.factorial(j)/(2**(j//2)*math.factorial(j//2))
        for j in range(0, order+1, 2)
    )


def time_integral(function, duration, panels=128):
    h = duration / panels
    values = [function(i*h) for i in range(panels+1)]
    total = (values[0]+values[-1]
             + 4*math.fsum(values[1:-1:2])+2*math.fsum(values[2:-1:2]))
    return h*total/3


def calculate():
    row = next(item for item in read_old("archive_2878_2896/2892/results.json")["rows"]
               if (item["n"],item["j"],item["z"]) == (5,-4,1))
    mass = read_old("archive_2824_2842/2837/inputs.json")["higgs_mass_GeV"]
    detuning = row["signed_mismatch_GeV"]/mass
    # The old single-parent all-spin rate fixes one effective bright-state coupling.
    drive2 = row["A"]["conditional_first_order"]/(64*row["rectangular_window_sinc_squared"])
    occupation = row["expected_mode_number"]
    full_r8 = read_old("archive_2878_2896/2895/results.json")["models"]["A"]["cubic_amplitude_remainder"]
    inertia, momentum, spread = 20000.0, 5.0, 25.0
    report = {"drive2_in_mass_units": drive2, "bare_detuning_over_mass": detuning,
              "inertia": inertia, "mean_input_p": momentum, "input_p_sd": spread,
              "rows": []}

    for b in (-1,1):
        shift = b/inertia
        mean_gap = detuning + shift*momentum+b*b/(2*inertia)
        sd_gap = abs(shift)*spread
        # Weighted absolute moments of the detuning from Cauchy-Schwarz.
        third_bound = math.sqrt(even_gaussian_moment(mean_gap,sd_gap,6))
        fourth_bound = math.sqrt(even_gaussian_moment(mean_gap,sd_gap,8))
        for duration in (4.0,7.5):
            def kernel(tau):
                return (duration-tau)*math.exp(-0.5*(sd_gap*tau)**2)

            p1 = 2*drive2*time_integral(
                lambda tau: kernel(tau)*math.cos(mean_gap*tau), duration)
            cov = -2*drive2*spread**2*shift*time_integral(
                lambda tau: kernel(tau)*tau*math.sin(mean_gap*tau), duration)
            upper_amp = math.sqrt(drive2)*duration
            odd_remainder = upper_amp**3/6
            high_order = (2*upper_amp+odd_remainder)*odd_remainder
            h = duration/128
            quadrature = (2*drive2*duration*h**4/180
                          * (duration*fourth_bound+4*third_bound))
            # Absolute floating point allowance against the natural scale of both integrals.
            p_error = high_order + quadrature + 5e-14*upper_amp**2
            cov_error = spread*(high_order+quadrature+5e-14*upper_amp**2)
            shift_on_hit = cov/p1
            ratio_error = (cov_error+abs(shift_on_hit)*p_error)/(p1-p_error)
            assert abs(shift_on_hit) > 100*ratio_error
            work = mean_gap*p1+shift*cov
            # The true tagged rate in the whole early preparation retains the residual scalar.
            # Bound the projected odd remainder uniformly in the initial mechanical momentum.
            full_r = full_r8*(duration/8)**3
            tag_amp = math.sqrt(occupation)*upper_amp
            uniform_prob_error = (2*tag_amp+full_r)*full_r + 2e-9*tag_amp**2
            full_p = occupation*p1
            full_p_error = occupation*p_error+uniform_prob_error
            full_bias_error = ((occupation*cov_error+spread*uniform_prob_error
                                +abs(shift_on_hit)*full_p_error)/(full_p-full_p_error))
            assert full_bias_error < abs(shift_on_hit)
            report["rows"].append({
                "b": b, "time": duration, "probability": p1, "p_abs_error": p_error,
                "probability_high_order_abs_bound": high_order,
                "quadrature_error_abs_bound": quadrature,
                "mean_total_impulse": b*p1,
                "conditional_initial_p_minus_mean": shift_on_hit,
                "conditional_final_p_minus_initial_ensemble_mean": b+shift_on_hit,
                "conditional_shift_absolute_error": ratio_error,
                "bare_work_all_starts_over_mass": work,
                "bare_work_absolute_error": abs(mean_gap)*p_error+abs(shift)*cov_error,
                "integrated_phase_component_if_c_equals_b": -b*p1/4096,
                "full_source_selected_rate": full_p,
                "full_source_selected_rate_error": full_p_error,
                "full_source_same_conditional_shift_error": full_bias_error,
            })
    return report


def verify(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            verify(actual[key],saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for got, expected in zip(actual,saved):
            verify(got,expected)
    else:
        assert math.isclose(actual,saved,rel_tol=2e-12,abs_tol=0.0),(actual,saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    outfile = HERE / "independent_results.json"
    if args.check:
        verify(result,json.loads(outfile.read_text(encoding="utf8")))
    else:
        outfile.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2897 independently checked the finite-inertia tag, filtered momentum and switch work")
