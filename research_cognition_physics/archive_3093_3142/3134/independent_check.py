"""Bound longitudinal spectral weight from diffraction, recoil and positivity."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
EV_J = 1.602176634e-19
U_KG = 1.66053906892e-27
HE4_U = 4.00260325413
RECOIL = (H/(2*math.pi))**2*1e20/(2*HE4_U*U_KG)/(EV_J*1e-3)


def tail_bounds(q, structure, cutoff):
    recoil = RECOIL*q*q
    center = recoil/structure
    r = min(1.,cutoff/center)
    p_low = 1/(4-3*r)
    high = 4*center/3
    high_fraction = (1-p_low)*high**4 / (p_low*cutoff**4 + (1-p_low)*high**4)
    sharp_tail = (256/27)*(1-r)/(r**4+(256/27)*(1-r))
    assert abs(high_fraction-sharp_tail) < 1e-12
    assert abs(p_low*cutoff + (1-p_low)*high - center) < 1e-12
    return {"q_inverse_A": q, "S": structure, "cut_meV": cutoff,
            "recoil_meV": recoil, "effective_first_moment_meV": center,
            "minimum_fraction_f_sum_above_cut": 1-r,
            "jensen_fraction_longitudinal_stress_above_cut": 1-r**4,
            "sharp_min_fraction_longitudinal_stress_above_cut": sharp_tail,
            "T0_extremizer_low_density_probability":p_low, "T0_extremizer_high_meV":high}


def matched_spectra():
    supports = [[1., 2.], [.5, 1.5]]
    probabilities = [[.6,.4], [.1,.9]]
    moments = [{str(p): sum(w*x**p for w,x in zip(weights,energies)) for p in [-1,0,1,4]}
               for energies,weights in zip(supports,probabilities)]
    center = moments[0]["1"]
    # A uniform continuum centered at 1.4, with matching inverse moment.
    def harmonic(d):
        return math.log((center+d)/(center-d))/(2*d)
    lo, hi = .001, center-.001
    for _ in range(60):
        mid = (lo+hi)/2
        if harmonic(mid) < moments[0]["-1"]:
            lo = mid
        else:
            hi = mid
    d = (lo+hi)/2
    assert abs(harmonic(d)-.8) < 1e-12
    for p in [-1,0,1]:
        assert abs(moments[0][str(p)]-moments[1][str(p)]) < 1e-12
    left, right = center-d, center+d
    return {"units": "multiply the illustrative energies by any positive common factor",
            "discrete_energies":supports, "discrete_weights":probabilities, "discrete_moments":moments,
            "uniform_continuum_endpoints":[left,right],
            "continuum_moments":{"-1":harmonic(d),"0":1.,"1":center,"4":(right**5-left**5)/(10*d)}}


def tidy(obj):
    if isinstance(obj,dict):
        return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [tidy(v) for v in obj]
    return round(obj,9) if isinstance(obj,float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    structure_row = [1.920, 1.329]
    illustrative_q_min = 1.910
    illustrative_S_max = 1.40
    result = tidy({"material": "bulk superfluid He4 at saturated vapour pressure",
                   "source_static": "https://doi.org/10.1103/PhysRevB.21.3638",
                   "static_raw_row_key_2_table14_1": "https://pages.uoregon.edu/rjd/vapor15.htm",
                   "roton_Stirling_energy_meV_and_width": [.7418,.0010],
                   "roton_Stirling_q_and_width_inverse_A": [1.920,.002],
                   "source_energy_table_IV": "https://arxiv.org/html/2012.09067",
                   "coefficient_meV_A2": RECOIL,
                   "central": [tail_bounds(*structure_row, cut) for cut in [.76,.80]],
                   "deliberately_widened_input_bounds": [tail_bounds(illustrative_q_min, illustrative_S_max, cut) for cut in [.76,.80]],
                   "matched_moments_counterexamples_T0": matched_spectra()})
    target = HERE/"independent_results.json"
    if args.check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3134 independent mismatch")
        print("3134 independent OK")
    else:
        target.write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
