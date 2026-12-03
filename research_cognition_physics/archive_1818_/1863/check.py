"""Finite energy-clock transducer and a counted transfer history of the paid X branch."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def primitive(x, front):
    x = np.clip(x, 0, 1)
    if front:
        return 6*x**2 - 8*x**3 + 3*x**4
    return 4*x**3 - 3*x**4


def clock_model(q, half, menu, cells, front):
    # Dimensionless phase variable t/P; the marked emission is [1/4,3/4].
    centers = .25 + .5*(np.arange(menu)+.5)/menu
    probability = np.diff(primitive(np.arange(menu+1)/menu, front))
    assert np.min(probability) >= 0 and abs(probability.sum()-1) < 2e-13
    offsets = np.arange(-half,half+1)
    harmonics = np.arange(1,2*half+1)
    characteristic = np.exp(-2j*math.pi*harmonics[:,None]*centers) @ probability
    # Fourier coefficients of normalized number, or stress/energy response.
    # Both are genuine positive quadratic kernels with unit full-period integral.
    def distribution(weights, reference_levels=None):
        auto = np.correlate(weights,weights,mode="full")[len(weights):]
        if reference_levels is not None:
            auto *= np.maximum(1-harmonics/reference_levels,0)
        factors = characteristic * auto
        def interval(start, end):
            length = end-start
            harmonic_integrals = (length*np.sinc(length*harmonics)
                                  * np.exp(1j*math.pi*harmonics*(start+end)))
            return float(length + 2*np.real(factors @ harmonic_integrals))
        bins = [interval(j/cells,(j+1)/cells) for j in range(cells)]
        assert min(bins)>0 and abs(sum(bins)-1)<5e-13
        return dict(cells=bins,midpoint=interval(0,.5),
                    in_intended_window=interval(.25,.75))
    dim = len(offsets)
    results = {name: distribution(weights) for name,weights in
               (("number",np.ones(dim)/math.sqrt(dim)),
                ("energy",np.sqrt(1+offsets/q)/math.sqrt(dim)))}
    levels = CFG["reference_coherent_levels"]
    results["energy_with_traced_coherent_reference"] = distribution(
        np.sqrt(1+offsets/q)/math.sqrt(dim), levels)
    results["number_with_traced_coherent_reference"] = distribution(
        np.ones(dim)/math.sqrt(dim), levels)
    expected = np.diff(primitive((np.arange(cells+1)/cells-.25)*2, front))
    results["target_cells"] = expected.tolist()
    results["target_midpoint"] = float(primitive(.5,front))
    for read in (v for v in results.values() if isinstance(v,dict)):
        read["eight_cell_total_variation"] = float(.5*np.abs(expected-read["cells"]).sum())
    # Independent direct integration of the energy kernel on a small calibration
    # menu, using one Fourier pulse per flag rather than lag autocorrelation.
    z,w = np.polynomial.legendre.leggauss(48)
    weights = np.sqrt(1+offsets/q)/math.sqrt(dim)
    total = 0.
    for segment in range(8):
        t = (segment+(z+1)/2)/16
        basis = np.exp(2j*math.pi*t[:,None]*offsets)*weights
        spectra = np.exp(-2j*math.pi*offsets[:,None]*centers)
        densities = abs(basis @ spectra)**2 @ probability
        total += (w @ densities)/32
    assert abs(total-results["energy"]["midpoint"]) < 3e-11
    # Read the finite clock's shift Gram matrix via the inclusive flat interval.
    for j,k in ((-half,half),(0,1),(2,2)):
        active_j = range(half-j,half-j+levels)
        active_k = range(half-k,half-k+levels)
        overlap = len(set(active_j).intersection(active_k))/levels
        assert abs(overlap-max(1-abs(j-k)/levels,0)) < 1e-14
    return results


def clean(value):
    if isinstance(value,dict):
        return {key:clean(item) for key,item in value.items()}
    if isinstance(value,list):
        return [clean(item) for item in value]
    if isinstance(value,int):
        return value
    return float(format(float(value),".12g"))


def run():
    old = runpy.run_path(str(HERE/CFG["transfer"]))
    result = old["run"]()
    mat = runpy.run_path(str(HERE/CFG["payment_strata"]))["CFG"]
    a = mat["radii"]["inner"]
    r = mat["radii"]["midpoint_clock"]
    mu0 = mat["new_static_fixture"]["inner_proper_mass_length_base"]
    e = result["active_payment"]["inner_local"]
    duration = old["CONFIG"]["source_clock_duration"]
    period = duration*CFG["period_over_1860_duration"]
    assert period == 2*duration and CFG["emission_start_over_1860_duration"] == .5
    q,half = CFG["carrier_harmonic_for_one_paid_grid"], CFG["mode_half_span"]
    assert q>half
    menu,cells = CFG["phase_menu_bins"], CFG["cell_count_in_period"]
    action = e*period/(2*math.pi*q)
    dim, frac = 2*half+1, half/q
    split = CFG["illustrative_quanta_per_distinct_paid_rung"]
    assert q % split == 0 and q//split > half
    sub=clock_model(q//split,half,menu,cells,True)["energy_with_traced_coherent_reference"]
    flags=4*int(math.log2(menu))
    assert 2**flags == menu**4
    for front in (True,False):
        weights = np.diff(primitive(np.arange(menu+1)/menu,front))*2**flags
        assert np.max(np.abs(weights-np.rint(weights))) < 1e-9
    assert max(abs((q+j)+(half-j)-(q+half)) for j in range(-half,half+1))==0
    assert abs(np.mean(np.arange(-half,half+1)))==0
    masks = {name: clock_model(q,half,menu,cells,front)
             for name,front in (("early",True),("late",False))}
    assert all(v["energy"]["eight_cell_total_variation"]<.012 for v in masks.values())
    def K2(cumulative_paid_fraction):
        mu = mu0 + e*(1-cumulative_paid_fraction)
        mass = mu-mu**2/(2*a)
        return (1-2*mass/r)/(1-2*mass/a)
    clock_slope = 2*e*(1/a-1/r)/(1-(mu0+e)/a)**3
    energy_key = "energy_with_traced_coherent_reference"
    time_key = "number_with_traced_coherent_reference"
    mid = {key:v[energy_key]["midpoint"] for key,v in masks.items()}
    observed = abs(K2(mid["early"])-K2(mid["late"]))
    old_gap = result["differences"]["mid_marker_middle_K_squared_gap"]
    assert abs(abs(K2(11/16)-K2(5/16))-old_gap)<5e-15
    energy_bias = max(abs(mid[key]-v["target_midpoint"]) for key,v in masks.items())
    count_bias = max(abs(v[time_key]["midpoint"]-mid[key]) for key,v in masks.items())
    alpha = CFG["two_history_family_error"]
    allowance = CFG["conditional_midpoint_budget"]
    sample_error = allowance-energy_bias
    assert sample_error>0
    # Energy-window effect implemented by finite passive frequency filter followed
    # by a time tag: (1+d)*indicator gives an unbiased normalized energy mean.
    n = math.ceil((1+frac)**2*math.log(4/alpha)/(2*sample_error**2))
    clock_error = old["CONFIG"]["single_squared_arrival_rate_error"]
    assert clock_slope*allowance<clock_error
    strata=result["source_denominators"]
    completions = {}
    for key,pay in strata.items():
        # Bernstein/Chernoff for a pre-declared raw supply. Confidence in obtaining
        # n successful payments is independent of the two-histories clock guarantee.
        l=math.log(1/.01)
        mean_needed=n+l+math.sqrt(l*l+2*n*l)
        samples=math.ceil(mean_needed/pay)
        completions[key]=dict(payment_probability=pay,expected_trials_to_accumulate_n=n/pay,
                              fixed_supply_for_at_least_n_with_failure_at_most_1pct=samples)
    # A physical shared raw ready flag defeats raw-ensemble concentration.
    pay=strata["per_ready_44"]
    variance_floor=pay*(1-pay)*mid["early"]**2
    scaled={name:clock_model(q*n,half,menu,cells,front)[energy_key]["midpoint"]
            for name,front in (("early",True),("late",False))}
    scaled_bias=max(abs(scaled[key]-masks[key]["target_midpoint"]) for key in scaled)
    scaled_n_bound=(1+frac/n)**2*math.log(4/alpha)/(2*(allowance-scaled_bias)**2)
    assert n >= math.ceil(scaled_n_bound)
    return clean(dict(paid_energy_length=e,proper_duration=duration,clock_period=period,
        action_length_squared=action,positive_frequency_band_inverse_length=[
            2*math.pi*(q-half)/period,2*math.pi*(q+half)/period],
        max_relative_energy_deviation=frac,clock_energy_mean_and_full_span_in_paid_units=[frac,2*frac],
        independent_timed_clock_in_units_of_one_rung=dict(
            initial_mean=(half+(CFG["reference_coherent_levels"]-1)/2)/q,
            initial_rms_spread=math.sqrt((CFG["reference_coherent_levels"]**2-1)/12)/q,
            maximum_reachable_energy=(2*half+CFG["reference_coherent_levels"]-1)/q),
        single_paid_free_field_relative_energy_rms=math.sqrt(half*(half+1)/3)/q,
        time_gate_certificate=dict(number_of_lines=dim,period=period,
            continuum_min_full_angular_bandwidth_times_duration_for_99pct=2*math.pi*.99,
            finite_clock_max_fraction_in_duration_T_with_one_line=duration/period,
            max_separate_99pct_narrow_quanta_from_one_rung_on_line=math.floor(frac*e*duration/(math.pi*action*.99))),
        finite_menu=dict(fair_birth_bits_for_exact_phase_choice=flags),
        alternative_one_rung_split=dict(number_of_small_excitations=split,
            paid_energy_per_quantum=e/split,positive_bandwidth_fraction=half/(q//split),
            midpoint_energy_fraction_early=sub["midpoint"],
            eight_cell_total_variation=sub["eight_cell_total_variation"],
            one_small_quantum_mean_energy_in_planck_units=e/(split*math.sqrt(action))),
        histories=masks,
        link_to_1860=dict(old_midpoint_clock_squared_gap=old_gap,
            clock_gap_using_coarse_energy_fractions=observed,
            absolute_single_history_energy_fraction_bias=energy_bias,
            midpoint_number_energy_difference_bound_at_two_points=count_bias,
            max_clock_squared_rate_derivative_vs_fraction=clock_slope,
            clock_rate_error_from_conditional_budget=clock_slope*allowance),
        supply=dict(n_paid_per_history_for_joint_95pct=n,sampling_error_budget=sample_error,
                    raw_supply_per_history=completions,
                    all_shared_ready_flag_early_energy_estimator_variance_floor=variance_floor,
                    scaled_single_shell_radii_factor=n,microscopic_carrier_harmonic_at_scaled_period=q*n,
                    scaled_energy_midpoints=scaled,scaled_sample_sufficiency_bound=math.ceil(scaled_n_bound))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    output = HERE/"results.json"
    if args.check:
        if json.loads(output.read_bytes()) != result:
            raise ValueError("1863 finite spectrum, clock, or inherited payment changed")
        print("1863 PASS",hashlib.sha256(output.read_bytes()).hexdigest()[:12])
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
