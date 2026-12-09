"""One preselected B16 solar source feeding both SNO neutron detectors."""
import argparse
import json
import runpy
from pathlib import Path

HOME = Path(__file__).resolve().parent
methods = runpy.run_path(str(HOME / "independent_check.py"))


def calculate():
    p = json.loads((HOME / "independent_inputs.json").read_text(encoding="utf8"))
    q = json.loads((HOME / "source_transfer_inputs.json").read_text(encoding="utf8"))
    knots = [i/10 for i in range(len(p["spectrum_energy_MeV_0p1_steps"]) + 1)]
    spectrum = (knots, [0] + p["spectrum_energy_MeV_0p1_steps"])
    hi = knots[-1]
    fold = methods["folded"]
    area = fold(0, hi, spectrum, ([0, hi], [1, 1]))
    xs = [(0, 0), (q["threshold_MeV"], 0)] + q["NC_cm2"]
    sigma = fold(0, hi, spectrum, tuple(map(list, zip(*xs)))) / area
    target = 2 * p["N_A"] * p["heavy_water_tonnes"] * 1e6 / p["molar_mass_g"]
    k = [sigma*target*86400*t*eff*1e6 for t,eff in zip(q["days"],q["eff"])]
    pairs = {}
    for name, flux in q["model_8B_flux_million"].items():
        counts = [scale*flux for scale in k]
        pairs[name] = {"counts": counts,"model_only_symmetric_widths":[v*q["flux_frac_width"] for v in counts],
                       "phase3_non_B8_required_at_central_values":q["phase3_NCD_total"]-counts[1]}
    survival = q["model_8B_flux_million"]["B16_AGSS09met"] / q["model_8B_flux_million"]["B16_GS98"]
    assert abs(survival*pairs["B16_GS98"]["counts"][0]-pairs["B16_AGSS09met"]["counts"][0]) < 1e-8
    return {"spectrum_weighted_NC_cross_cm2":sigma, "counts_per_million_per_cm2_s":k,
            "conditional_counts":pairs,"active_fraction_in_high_source_for_identical_neutrons":survival,
            "second_phase_inferred_active_flux_million":q["phase2_signal"]/k[0],
            "third_phase_signal_from_second_only":q["phase2_signal"]*k[1]/k[0],
            "third_phase_non_B8_from_second_and_NCD_total":q["phase3_NCD_total"]-q["phase2_signal"]*k[1]/k[0]}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=calculate()
    if ap.parse_args().check:
        methods["compare"](result,json.loads((HOME/"source_transfer_results.json").read_text(encoding="utf8")))
        print("3733 B16-to-neutron two-phase cross-check verified")
    else:
        print(json.dumps(result,indent=2))
