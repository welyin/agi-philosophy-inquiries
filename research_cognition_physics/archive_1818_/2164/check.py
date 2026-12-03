"""Near-ambient Raman/volume reciprocity and a delayed optical-depletion holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def survive(t, tau):
    return math.exp(-t/tau)


def window(t0, width, tau):
    return tau*survive(t0, tau)*(-math.expm1(-width/tau))


def pulse_response(age, tau, daughter_ratio):
    # Positive for a source retained on the OFF branch; removed on ON branch.
    return survive(age, tau) + daughter_ratio*(-math.expm1(-age/tau))


def agree(left, right):
    assert math.isclose(left, right, rel_tol=2e-10, abs_tol=1e-42), (left, right)


def calc():
    data = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    c, m, opt, d = (data[key] for key in
                    ['constants_SI', 'occelli', 'optical', 'design'])
    hc_cm = c['h_Js']*c['c_ms']*100
    freq = m['ambient_wavenumber_cm_inv']
    energy = hc_cm*freq
    bulk = m['ambient_isothermal_bulk_GPa']
    slope = m['quadratic_fit_linear_coefficient_per_GPa']
    coupling = hc_cm*bulk*slope
    relaxation_volume = hc_cm*slope/1e9
    agree(coupling/(bulk*1e9), relaxation_volume)
    global_fit = energy*m['global_gamma']
    # Independent finite difference at zero compressive pressure on a model
    # with the registered local tangent, including kinematic compression.
    eps = 1e-4
    plus, minus = [hc_cm*(freq-slope*bulk*math.expm1(x)) for x in (eps, -eps)]
    approx = (minus-plus)/(2*eps)
    assert abs(approx/coupling-1) < 2e-8
    tau, T = opt['lifetime_ps'], d['window_ps']
    number_floor = opt['conditional_P1_model']-opt['thermal_occupation']
    impulse = coupling*window(0, T, tau)*1e-12
    conversion = d['volume_strain_per_meter']
    # These rows show how much of a total mechanical window can be assigned
    # to the parent for a separately bounded daughter response.
    contamination = {}
    for gate in d['short_windows_ps']:
        parent_time = window(0, gate, tau)
        contamination[str(gate)] = d['bounded_daughter_abs_over_parent']*(gate-parent_time)/parent_time

    d1, d2 = d['pulse_delays_ps']
    ratio = survive(d2-d1, tau)
    read = d['read_fraction_example']
    extraction = [read*number_floor*survive(delay, tau) for delay in (d1, d2)]
    agree(extraction[1]/extraction[0], ratio)
    # Independent quadrature: force-time integral versus closed formula.
    steps = 4000
    middle = [T*(i+0.5)/steps for i in range(steps)]
    shape_results = {}
    for daughter in d['daughter_response_over_parent']:
        numerical = sum(pulse_response(t, tau, daughter) for t in middle)*T/steps
        analytical = daughter*T+(1-daughter)*window(0, T, tau)
        assert abs(numerical-analytical) < 2e-8
        times, kernel = d['example_response_sample_times_ps'], d['example_readout_kernel']
        traces = [sum(amp*w*pulse_response(age, tau, daughter) for age, w in zip(times, kernel))
                  for amp in extraction]
        agree(traces[1], traces[0]*ratio)
        nxt = daughter*T+(1-daughter)*window(T, T, tau)
        shape_results[str(daughter)] = {
            'window_integrals_per_initial_quantum_Js':[coupling*x*1e-12 for x in (analytical,nxt)],
            'delayed_over_early_linear_readout':traces[1]/traces[0]}
    tr = d['calibration_tolerance_relative_example']
    de = m['linear_coefficient_last_error']
    db = m['bulk_last_error_GPa']
    bracket = [hc_cm*(bulk+sign*db)*(slope+sign*de)*(1+sign*tr) for sign in (-1,1)]
    return {'energy_per_quantum_J':energy, 'energy_eV':energy/c['elementary_charge_C'],
            'local_gamma':coupling/energy, 'local_integrated_pressure_J':coupling,
            'global_fit_integrated_pressure_J':global_fit,
            'global_relative_difference':global_fit/coupling-1,
            'alternate_Boppart_relative_to_local':data['boppart']['published_linear_slope_per_GPa']/slope-1,
            'relaxation_volume_m3':relaxation_volume, 'relaxation_volume_Angstrom3':relaxation_volume*1e30,
            'conditional_mean_occupation_excess_floor':number_floor,
            'window_ps':T,'parent_integral_per_quantum_Js':impulse,
            'central_model_herald_integral_floor_Js':number_floor*impulse,
            'actual_force_example_per_quantum_N':coupling*conversion,
            'actual_impulse_example_per_quantum_Ns':impulse*conversion,
            'linear_read_ratios_later_over_early':ratio,
            'ratio_lifetime_interval_only':[survive(d2-d1,t) for t in opt['lifetime_95_ps']],
            'read_removed_excess_floor_examples':extraction,
            'parent_at_t0_J_interval_with_assumed_transfer_tolerance':bracket,
            'upper_contamination_relative_to_parent':contamination,
            'daughter_competitors':shape_results}


def stable(obj):
    if isinstance(obj, float):
        return float(format(obj,'.10g'))
    if isinstance(obj, dict):
        return {k:stable(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [stable(v) for v in obj]
    return obj


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = stable(calc())
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.check:
        assert result == json.loads((HERE/'results.json').read_text(encoding='utf8'))
        print('2164 optical phonon stress and delayed readout verified', hashlib.sha256(serialized.encode()).hexdigest()[:12])
    else:
        print(serialized)
