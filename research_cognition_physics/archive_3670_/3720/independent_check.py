"""Independent spectral moment and common-observable counterexample for 2012 Rb."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def lorentz_cdf_integral(omega, halfwidth, band, kappa):
    # For X distributed as Cauchy(omega,gamma), set X=omega+gamma tan(t).
    # The transformed density is constant, even for a very narrow line.
    low,high = band
    t0 = math.atan((low-omega)/halfwidth)
    t1 = math.atan((high-omega)/halfwidth)
    def weighted(t):
        frequency = omega+halfwidth*math.tan(t)
        return frequency*kappa*kappa/(kappa*kappa+frequency*frequency)
    count = 16384
    dt = (t1-t0)/count
    terms = [weighted(t0),weighted(t1)]
    terms.extend((4 if i%2 else 2)*weighted(t0+i*dt) for i in range(1,count))
    return dt*math.fsum(terms)/(3*math.pi)


def calculate():
    omega = 110.0  # Cyclic kHz; all rational filter factors are unit-invariant.
    kappa = 1820.0
    gain = kappa**2/(kappa*kappa+omega*omega)
    def correction(width, bands):
        halfwidth = width/2
        exact = omega*kappa*kappa/((kappa+halfwidth)**2+omega*omega)
        numerical = math.fsum(lorentz_cdf_integral(omega,halfwidth,b,kappa) for b in bands)
        return [exact/(omega*gain),numerical/exact]

    outputs = {}
    for width in (.46,3.0,4.0):
        key = str(width)
        point, wide = correction(width,[(-200,200)])
        _, narrow = correction(width,[(-130,-90),(90,130)])
        # Independent convergence test without endpoint singular quadrature.
        _, check = correction(width,[(-200,-100),(-100,0),(0,100),(100,200)])
        assert abs(wide-check) < 2e-6
        outputs[key] = {"moment_exact_over_narrow_line":point,
                        "moment_within_abs_200_kHz_over_exact":wide,
                        "moment_in_two_90_to_130_kHz_windows_over_exact":narrow}

    h, kb = 6.62607015e-34,1.380649e-23
    theta = h*omega*1e3/kb*1e6
    def thermo(microkelvin):
        x = theta/microkelvin
        n = 1/math.expm1(x)
        return {"quantum_occupation":n,"classical_occupation":1/x,
                "heat_capacity_NkB":2+x*x*n*(1+n)}
    sample_count = 4000
    # Scaled mode profiles for 4 equal groups of 1000 atoms. Unit occupation
    # in either mode contributes 1/N to each atom and ±1/N to the pair 1,2.
    bright,v,w = [[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1]]
    def scalar(a,b):
        return sum(x*y for x,y in zip(a,b))/4
    assert scalar(bright,v)==scalar(bright,w)==scalar(v,w)==0
    assert scalar(v,v)==scalar(w,w)==1
    per_atom_1 = [x*x/sample_count for x in v]
    per_atom_2 = [x*x/sample_count for x in w]
    assert per_atom_1==per_atom_2
    result = {
        "accepted_Gamma_over_2pi_kHz":.46,"preprint_Gamma_over_2pi_kHz":1.5,
        "cavity_peak_filter":gain,"exact_moment_and_example_windows":outputs,
        "sideband_gain_common_relative_power_if_epsilon14_or18":[.16/.14,.16/.18],
        "thermal_quantum_microK":theta,"at_2p9_microK":thermo(2.9),
        "at_2p85_microK":thermo(2.85),"temperature_corresponding_to_quantum_n0p54":theta/math.log1p(1/.54),
        "example_contribution_at_C0p4":.4*gain/2,
        "mode_occupation_implied_if_same_shot_C0p4_T2p85":thermo(2.85)["quantum_occupation"]+.4*gain/2,
        "dark_test_added_phonons_per_atom":per_atom_1[0],
        "pair_12_added_re_bdagger_b":[v[0]*v[1]/sample_count,w[0]*w[1]/sample_count]}
    assert outputs["0.46"]["moment_exact_over_narrow_line"]>0.999
    assert 0<outputs["4.0"]["moment_in_two_90_to_130_kHz_windows_over_exact"]<.96
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    target=HERE/"independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8-sig"))==result
        print("3720 independent verified")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
