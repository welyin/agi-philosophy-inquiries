"""Recompute the two calibrations and a held-out relative phase statistic."""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
E = 1.602176634e-19


def calculate(d):
    frequencies = [1e9 * f for f in d["frequency_ghz"]]
    loss = d["quoted_energy_loss_per_s"]
    k = math.sqrt(math.prod(loss))
    rates = [1e6 * r for r in d["two_brightnesses_flux_mphotons_per_s_per_arm"]]
    ns = d["two_brightnesses_geometric_population"]
    energy = H * sum(frequencies)
    cases = []
    for r, n in zip(rates, ns):
        cases.append({"indicated_population_from_rate": r/k,
                      "rate_from_given_population_M_per_s": n*k/1e6,
                      "required_factor_if_nominal_n": r/(k*n),
                      "ideal_external_current_pA": 2*E*r*1e12,
                      "matched_radiative_output_fW": energy*r*1e15,
                      "power_by_band_fW": [H*f*r*1e15 for f in frequencies]})
    rate_margin = 1e6*d["illustrative_rounding_halfwidths_not_confidence_intervals"]["rate_mphotons_s"]
    n_margin = d["illustrative_rounding_halfwidths_not_confidence_intervals"]["occupation"]
    def ranges(pair, margin):
        a,b=pair
        return [(b-margin)/(a+margin), (b+margin)/(a-margin)]
    flux_box, n_box = ranges(rates,rate_margin),ranges(ns,n_margin)
    assert flux_box[1] < n_box[0]
    delay = 1e-9*d["analyst_chosen_delay_ns"]
    phase_cases = []
    for sig in d["six_settings"]["fitted_frequency_noise_sigma_mhz"]:
        var = (2*math.pi*sig*1e6*delay)**2
        v = math.exp(-var/2)
        for corr in (-1.0,0.0,0.3,1.0):
            direct = math.exp(-var*(1+corr))
            echo = math.exp(-var*(1-corr))
            assert math.isclose(echo, v**4/direct, rel_tol=1e-12)
        signed_floor = 4*v*v/(1+v**4)-1
        cosa = math.sqrt((1+v**4)/2)
        cosb = v/cosa
        assert abs(signed_floor-(2*cosb**2-1)) < 1e-12
        uniform_lower = math.sqrt(2*math.pi/var)*math.exp(-math.pi**2/(2*var))
        phase_cases.append({"sigma_MHz": sig, "single_interval_envelope": v,
                            "two_intervals_shared_direct": v**4, "two_intervals_shared_echo": 1,
                            "two_intervals_refreshed_direct_and_echo": v**2,
                            "sharp_echo_lower_using_two_delays":signed_floor,
                            "certified_uniform_slope_fraction_at_least":uniform_lower})
    assert phase_cases[3]["certified_uniform_slope_fraction_at_least"]>.20
    # Odd prime grid tests pairwise uniformity of the affine phase model.
    prime = 11
    def phase(j, origin, slope, acceleration):
        return (origin+j*slope+acceleration*j*(j-1)//2)%prime
    def histogram(j,k,acc):
        freq = [0]*prime**2
        for origin in range(prime):
            for slope in range(prime):
                freq[prime*phase(j,origin,slope,acc)+phase(k,origin,slope,acc)]+=1
        return freq
    for j in range(4):
        for k_index in range(j+1,8):
            assert histogram(j,k_index,0)==histogram(j,k_index,5)==[1]*prime**2
    # The pi-accelerated continuous-circle branch leaves 2251's four-window
    # balanced phase unchanged on every integer grid translate.
    def chirp(j):
        return j*(j-1)//2
    for j in range(17):
        x,y,z,w=[chirp(i) for i in range(j,j+4)]
        assert (x-2*y+z)%2==1 and (-x+y+z-w)%2==0
    # Non-Gaussian control: discrete joint phases retain the same single-step
    # and double-step characteristic values, but different echo amplitudes.
    def phase_moments(a):
        grid=[j*math.pi/2 for j in range(4)]
        def expectation(fn):
            return sum((1+2*a*math.cos(x-y))*fn(x,y)/16 for x in grid for y in grid)
        return [expectation(fn) for fn in
                (lambda x,y:math.cos(x),lambda x,y:math.cos(y),
                 lambda x,y:math.cos(x+y),lambda x,y:math.cos(x-y))]
    for a in (-.5,.5):
        assert all(abs(x-y)<1e-12 for x,y in zip(phase_moments(a),[0,0,0,a]))
    return {"kappa_from_Q_MHz_angular_per_us":[2*math.pi*f/q/1e6 for f,q in zip(frequencies,d["loaded_Q"])],
            "geometric_kappa_M_per_s":k/1e6,"pair_resonance_uV":1e6*energy/(2*E),
            "width_to_bias_rms_nV":1e9*H*d["single_line_width_mhz"]*1e6/(2*E),
            "two_brightnesses":cases,"flux_ratio_box":flux_box,"population_ratio_box":n_box,
            "forced_through_origin_bright_rate_M_per_s":rates[0]*ns[1]/ns[0]/1e6,
            "gain_ratio_bright_over_dim":(rates[1]/ns[1])/(rates[0]/ns[0]),
            "phase_cases":phase_cases,
            "grid_counterexample_fourth_setting":{"uniform_fraction_used":0.20,
                "all_pair_phase_laws_preserved_on_integer_grid":True,
                "round_2251_balanced_four_time_phase_factor":1,
                "echo_no_acceleration":1,"echo_pi_accelerated_uniform_branch":0.6,
                "finite_grid_pair_bijection_order":prime},
            "nongaus_discrete_moments_minus_and_plus":[phase_moments(-.5),phase_moments(.5)]}


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,float):
        return round(x,11) or 0.0
    return x


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    raw=(json.dumps(stable(calculate(d)),sort_keys=True,indent=2)+"\n").encode("utf-8")
    dest=HERE/"results.json"
    if args.check:
        if dest.read_bytes()!=raw:
            raise SystemExit("stored results differ")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
