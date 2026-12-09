"""Solar B-8 antineutrinos: absolute deuteron rate and two detector windows."""
import argparse
from bisect import bisect_right
import json
from math import exp, isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interpolate(table, energy):
    knots, values = table
    if energy < knots[0] or energy > knots[-1]:
        return 0.0
    if energy == knots[-1]:
        return values[-1]
    idx = bisect_right(knots, energy) - 1
    frac = (energy - knots[idx]) / (knots[idx + 1] - knots[idx])
    return values[idx] + frac * (values[idx + 1] - values[idx])


def folded(lo, hi, density, response):
    # Simpson is exact for the product of two linearly interpolated tables
    # on each subinterval, up to roundoff.
    knots = sorted({lo, hi, *(x for x in density[0] + response[0] if lo < x < hi)})
    def weight(x):
        return interpolate(density, x) * interpolate(response, x)
    return sum((b-a) * (weight(a) + 4 * weight((a+b)/2) + weight(b)) / 6
               for a, b in zip(knots, knots[1:]))


def cdf_two(lam):
    return exp(-lam) * (1 + lam + lam**2 / 2)


def compute(data):
    spectrum = data["spectrum_energy_MeV_0p1_steps"]
    energy = [i/10 for i in range(len(spectrum) + 1)]
    density = (energy, [0] + spectrum)
    unit = ([0, energy[-1]], [1, 1])
    norm = folded(0, energy[-1], density, unit)
    cross = [(0, 0), (data["threshold_MeV"], 0)] + data["cross_energy_MeV_and_barCC_cm2"]
    response = tuple(map(list, zip(*cross)))
    sigma = folded(4, 14.8, density, response) / norm
    nuclei = 2 * data["N_A"] * data["heavy_water_tonnes"] * 1e6 / data["molar_mass_g"]
    produced = (sigma * nuclei * data["total_flux_cm2_s"] * data["live_days"]
                * data["unit_seconds_per_day"])
    sum_eff = sum(row["eff"] for row in data["topologies"])
    tagged = sum_eff * produced
    sno = data["sno"]
    kam = data["kamland"]
    published_equivalent = sno["signal_limit"] * (
        sno["window_fraction"] * data["total_flux_cm2_s"] / sno["flux_limit"])
    low = 0
    high = 15
    for _ in range(75):
        mid = (low + high) / 2
        if cdf_two(mid) > .1:
            low = mid
        else:
            high = mid
    window = lambda a,b: folded(a,b,density,unit) / norm
    blind = window(1,1.6)
    assert folded(1, 1.6, density, response) == 0
    assert isclose(folded(0,2,([0,2],[0,2]),([0,2],[0,2])),8/3)
    return {
        "table_integral":norm,"reference_deuterons":nuclei,
        "fraction_in_analysis_window":window(4,14.8),"full_flux_weighted_cross_cm2":sigma,
        "unselected_reactions_if_all_converted":produced,"tagged_if_all_converted":tagged,
        "signal_per_topology_at_1_percent":{r["tag"]:r["eff"]*produced*.01 for r in data["topologies"]},
        "tagged_systematic_endpoint_box_at_1_percent":[
            .01*produced*sum(r["eff"]-r["minus"] for r in data["topologies"]),
            .01*produced*sum(r["eff"]+r["plus"] for r in data["topologies"])],
        "published_equivalent_events_if_all_converted":published_equivalent,
        "fold_fractional_difference":tagged/published_equivalent-1,
        "zero_background_one_sided_90_signal_max":high,
        "zero_background_90_fraction_on_folded_scale":high/tagged,
        "central_background_poisson_lower_tail_at_1_percent":cdf_two(tagged*.01+sno["background"]),
        "window_flux_at_one_per_mille_SNO":.001*sno["window_fraction"]*data["total_flux_cm2_s"],
        "window_flux_at_one_per_mille_KamLAND":.001*kam["window_fraction"]*data["total_flux_cm2_s"],
        "fraction_limit_common_norm_SNO":sno["flux_limit"]/(sno["window_fraction"]*data["total_flux_cm2_s"]),
        "fraction_limit_common_norm_KamLAND":kam["flux_limit"]/(kam["window_fraction"]*data["total_flux_cm2_s"]),
        "low_invisible_flux_share":blind,"low_invisible_energy_per_parent_MeV":
            folded(1,1.6,density,([0,energy[-1]],[0,energy[-1]]))/norm}


def compare(got, expected):
    if isinstance(got, dict):
        assert got.keys() == expected.keys()
        for k in got:
            compare(got[k], expected[k])
    elif isinstance(got, list):
        assert len(got) == len(expected)
        for x, y in zip(got, expected):
            compare(x, y)
    else:
        assert isclose(got, expected, rel_tol=1e-11, abs_tol=1e-85), (got, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = compute(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8")))
    if parser.parse_args().check:
        compare(result,json.loads((HERE / "independent_results.json").read_text(encoding="utf8")))
        print("3733 folded spectrum, same-target antineutrino search and energy null verified")
    else:
        print(json.dumps(result,indent=2))
