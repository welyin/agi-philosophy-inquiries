"""Independent finite-temperature centroid test; SI and ordinary frequencies throughout."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PLANCK = 6.62607015e-34
KB = 1.380649e-23
G = 1.72e6
GAP = 50e9
FM = 8.73e6
T = 300.0
C_NEAR = 46.0


def variance(g, gap, f, temperature):
    return (2*g/gap)**2 / math.tanh(PLANCK*f/(2*KB*temperature))


def thermal_ratio(var, bare_offset=0.0, count=1200):
    # Normal-coordinate Gaussian; beyond 12 standard deviations its mass is <4e-33.
    step = 24/count
    def value(z):
        return (math.exp(-z*z/2)/math.sqrt(2*math.pi)
                /(1+(bare_offset+math.sqrt(var)*z)**2)**1.5)
    return step/3*math.fsum((1 if j in (0,count) else 4 if j%2 else 2)
                            *value(-12+step*j) for j in range(count+1))


def calculate():
    c0 = G**2/GAP
    var = variance(G,GAP,FM,T)
    ratio = thermal_ratio(var)
    assert abs(ratio-thermal_ratio(var,count=2400))<2e-14
    lower = (1+var)**(-1.5)
    assert lower <= ratio <= 1
    required_mean_square = (c0/C_NEAR)**(2/3)-1
    thermal_factor = required_mean_square/(2*G/GAP)**2
    required_temp = PLANCK*FM/(KB*math.log1p(2/(thermal_factor-1)))
    minimum_offset = math.sqrt(required_mean_square-var)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo+hi)/2
        if c0*thermal_ratio(var,mid)>C_NEAR:
            lo = mid
        else:
            hi = mid
    # Illustrative absolute hard errors, not estimates of publication uncertainties.
    g_lo,g_hi = 1.70e6,1.74e6
    gap_lo,gap_hi = 49e9,51e9
    c_hi,t_hi = 47.,310.
    maxvar = variance(g_hi,gap_lo,FM,t_hi)
    c0_lo = g_lo**2/gap_hi
    offset_lo = math.sqrt((c0_lo/c_hi)**(2/3)-1-maxvar)
    common = C_NEAR-c0/(1+.1**2)**1.5
    imbalance, read_error = .03, 5.
    halfwidth = 4*imbalance*c0+read_error
    center_a,center_b = 0.,4*common
    assert center_b+halfwidth < center_a-halfwidth
    return {
        "original_ordinary_frequency_units":{
            "linear_GHz_per_nm_using_16fm":G/1e9/(16e-6),
            "inferred_245Hz_in_THz_per_nm2":245/1e12/(16e-6)**2,
            "upper_fit_Hz":C_NEAR,
            "weak_shift_Hz_per_photon_from_upper_fit":2*C_NEAR},
        "at_300K_for_constant_photon_load_centroid":{
            "closed_model_max_curvature_Hz":c0,
            "rms_displacement_over_xzpf":math.sqrt(var)*GAP/(2*G),
            "dimensionless_differential_detuning_rms":math.sqrt(var),
            "center_ratio_lower_bound":lower,
            "center_curvature_lower_bound_Hz":c0*lower,
            "center_thermal_curvature_Hz":c0*ratio,
            "minimum_temperature_K_if_smearing_alone":required_temp,
            "minimum_static_bare_slot_gap_GHz_for_46Hz":GAP*minimum_offset*1e-9,
            "static_bare_slot_gap_GHz_solving_gaussian_average":GAP*(lo+hi)/2e9},
        "hypothetical_hard_boxes":{
            "linear_MHz":[g_lo/1e6,g_hi/1e6], "center_gap_GHz":[gap_lo/1e9,gap_hi/1e9],
            "centroid_curvature_Hz":[45,c_hi], "temperature_ceiling_K":t_hi,
            "lower_bound_center_curvature_Hz":c0_lo/(1+maxvar)**1.5,
            "lower_bound_bare_static_separation_GHz":gap_lo*offset_lo/1e9},
        "balanced_dual_branch_weak_response_Hz_per_each_mean_photon":{
            "pure_crossing_nominal":center_a,
            "common_term_competitor_nominal":center_b,
            "three_percent_differential_loading_and_5Hz_readout_halfwidth":halfwidth,
            "pure_interval":[center_a-halfwidth,center_a+halfwidth],
            "common_interval":[center_b-halfwidth,center_b+halfwidth]}}


if __name__=="__main__":
    path = HERE/"independent_results.json"
    # Round to experimentally and numerically stable precision before cross-runtime comparison.
    def round_all(x):
        if isinstance(x,dict):
            return {k:round_all(v) for k,v in x.items()}
        if isinstance(x,list):
            return [round_all(v) for v in x]
        return round(x,8) if isinstance(x,float) else x
    results = round_all(calculate())
    if "--check" in sys.argv:
        if results != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3647 independent mismatch")
        print("3647 independent verified")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
