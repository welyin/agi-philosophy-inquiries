"""Invert a solar active-source ledger using printed, separately identified observations."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent


def interval(values):
    values = list(values)
    return [round(min(values), 8), round(max(values), 8)]


def calculate():
    # Fractional yearly source rates in units of 1e-14, positive for outward flux.
    photons = (6.719, 6.801)
    accretion = (0., 1.)
    old_wind, period_wind = (3.,6.6), (1.9,3.1)
    orbital = {"EPM2019_published_three_sigma": ((-11.6,-8.8),old_wind),
               "MESSENGER_one_printed_width": ((-7.6,-4.66),old_wind),
               "MESSENGER_one_width_epoch_wind": ((-7.6,-4.66),period_wind),
               "2024_solution_III_three_sigma_epoch_wind": ((-6.5,-.3),period_wind)}
    # 2018 Borexino pp flux times the mean neutrino energy, divided by irradiance.
    pp_flux = (5.1e10,6.9e10)  # cm^-2 s^-1, stat and systematic widths added
    joules_per_MeV = 1.602176634e-13
    mean_energy = .2668 * joules_per_MeV
    # Separate published 1976-2017 irradiance reconstruction, a scale transfer.
    irradiance = (1360.6,1361.6)  # W/m²
    ratios = [n*1e4*mean_energy/i for n,i in product(pp_flux,irradiance)]
    rlo,rhi = min(ratios),max(ratios)
    results = {"pp_to_photon_energy_flux": interval(ratios),
               "pp_energy_flux_W_m2_central": round(6.1e10*1e4*mean_energy,8),
               "pp_equivalent_fractional_loss_in_units_1e-14_yr":interval(
                   p*r for p,r in product(photons,(rlo,rhi)))}
    for name, (rates,wind) in orbital.items():
        # v = s + a - w - (alpha + r) p.  Here s=0 and the pp weight is one.
        alpha = interval((a-w-v)/p-r for a,w,v,p,r in
                         product(accretion,wind,rates,photons,(rlo,rhi)))
        results[name] = {"alpha_gamma_if_residual_zero":alpha,
                         "zero_photon_weight_feasible":alpha[0]<=0<=alpha[1],
                         "unit_photon_weight_feasible":alpha[0]<=1<=alpha[1],
                         "residual_rate_if_alpha_gamma_zero":interval(
                              v-a+w+r*p for a,w,v,p,r in
                              product(accretion,wind,rates,photons,(rlo,rhi)))}
    assert not results["EPM2019_published_three_sigma"]["zero_photon_weight_feasible"]
    assert results["MESSENGER_one_printed_width"]["zero_photon_weight_feasible"]
    assert not results["MESSENGER_one_width_epoch_wind"]["zero_photon_weight_feasible"]
    assert results["2024_solution_III_three_sigma_epoch_wind"]["zero_photon_weight_feasible"]
    assert results["EPM2019_published_three_sigma"]["unit_photon_weight_feasible"]
    photon_difference = 6.76 * .002
    results["two_epoch_example_0p2_percent_luminosity_contrast"] = {
        "zero_vs_unit_difference_per_yr": photon_difference*1e-14,
        "midpoint_total_residual_budget_per_yr": photon_difference*.5e-14,
    }
    # Explicit null direction for arbitrary independent positive or negative residual.
    p, r, alpha, s = 6.76, (rlo+rhi)/2, .75, 0.
    for shift in (-2,1,10):
        assert abs((s+shift*p)-(alpha+shift+r)*p-(s-(alpha+r)*p)) < 1e-12
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(calculate(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if raw != path.read_bytes():
            raise ValueError("solar source constraints changed")
    else:
        path.write_bytes(raw)
    print("1996 independent",hashlib.sha256(raw).hexdigest()[:12])
