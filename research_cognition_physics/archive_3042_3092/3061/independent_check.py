"""Band-limited travel-time test and a neutral finite traceless-current construction."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def source_difference():
    """Exact lattice continuity with a translated localized traceless tensor H."""
    points = itertools.product(range(-5, 7), repeat=3)
    shift = (2, -1, 1)
    def tensor(site, step):
        coords = [site[j]-step*shift[j] for j in range(3)]
        chi = math.prod(max(0, 2-abs(v)) for v in coords)
        return (chi, -chi, 0)  # diagonals of H; off-diagonals vanish
    def divergence(site, func):
        out = []
        for j in range(3):
            neighbor = list(site)
            neighbor[j] -= 1
            out.append(func(site)[j]-func(neighbor)[j])
        return out
    first = lambda site: tensor(site, 0)
    last = lambda site: tensor(site, 1)
    def current(site):
        return [x-y for x, y in zip(first(site), last(site))]
    total = [0, 0, 0]
    max_residual = occupied = max_trace = 0
    for site in points:
        qi, qf, div_j = [divergence(site, func) for func in (first, last, current)]
        for j in range(3):
            total[j] += qf[j]
            max_residual = max(max_residual, abs(qf[j]-qi[j]+div_j[j]))
        max_trace = max(max_trace, abs(sum(current(site))))
        occupied += any(qf)
    assert max_residual == max_trace == 0 and total == [0, 0, 0] and occupied > 0
    return dict(displacement=shift, total_charge=total, nonzero_endpoint_sites=occupied,
                max_local_continuity_error=max_residual, max_current_trace=max_trace)


def run():
    day_s = 86400
    year_s = 365.25*day_s
    parsec_m = 149597870700 * 648000 / math.pi
    source_distance_mpc = 40.7-1.4-1.9
    photon_years = source_distance_mpc * 1e6 * parsec_m / 299792458 / year_s
    delta_arrival_s = 120.
    assumed_emission_window_y = 1e6
    bands_hz = (50., 100.)
    frequency_ratio = bands_hz[1]/bands_hz[0]
    adopted = assumed_emission_window_y + delta_arrival_s/year_s
    max_power = math.log((photon_years + adopted)/(photon_years - adopted))/math.log(frequency_ratio)
    bounds = []
    for z in (2, 3):
        t_ratio = frequency_ratio**((z-1)/z)
        minimum = photon_years*(t_ratio-1)/(t_ratio+1)
        optimal_t_hi = 2*photon_years/(t_ratio+1)
        assert math.isclose(t_ratio*optimal_t_hi-photon_years, photon_years-optimal_t_hi)
        bounds.append(dict(z=z, low_to_high_travel_ratio=t_ratio,
                           minimum_emission_window_y=minimum-delta_arrival_s/year_s))
    return dict(host_distance_low_sensitivity_Mpc=source_distance_mpc,
                reference_photon_travel_y=photon_years, window_band_Hz=bands_hz,
                received_offset_window_s=delta_arrival_s, declared_source_emission_window_y=assumed_emission_window_y,
                abs_group_power_max_in_window=max_power, pure_power_thresholds=bounds,
                static_equal_charge_radial_vs_transverse_ratio={"traceful":4/3, "traceless":8/7},
                translated_traceless_neutral_source=source_difference())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        assert json.loads(json.dumps(result)) == json.loads((HERE/"independent_results.json").read_text(encoding="utf8"))
        print("3061 finite-band, anisotropic static field and neutral-current checks passed")
    else:
        print(json.dumps(result, indent=2))
