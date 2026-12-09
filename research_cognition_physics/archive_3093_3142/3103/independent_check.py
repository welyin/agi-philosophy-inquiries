"""Independent BL277 two-epoch test using tabulated relative positions and JPL geometry."""
import argparse
import datetime as dt
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AU_KM = 149597870.7
LIGHT_KM_S = 299792.458
GM_J_KM3_S2 = 126686530.0
MICROARCSEC_PER_RAD = math.degrees(1) * 3600e6

# JPL Solar System Dynamics, Approximate Positions, 1800-2050, Table 1.
ELEMENTS = {
    "emb": ((1.00000261, .01671123, -.00001531, 100.46457166, 102.93768193, 0),
            (.00000562, -.00004392, -.01294668, 35999.37244981, .32327364, 0)),
    "jupiter": ((5.20288700, .04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
                (-.00011607, -.00013253, -.00183714, 3034.74612775, .21252668, .20469106)),
}


def heliocentric(body, centuries):
    base, rate = ELEMENTS[body]
    a, e, inclination, longitude, peri, node = [
        v + centuries * dv for v, dv in zip(base, rate)
    ]
    mean = math.radians((longitude - peri + 180) % 360 - 180)
    anomaly = mean
    for _ in range(8):
        anomaly -= (anomaly - e * math.sin(anomaly) - mean) / (1 - e * math.cos(anomaly))
    assert abs(anomaly - e * math.sin(anomaly) - mean) < 1e-14
    x = a * (math.cos(anomaly) - e)
    y = a * math.sqrt(1 - e * e) * math.sin(anomaly)
    arg, node, inc = map(math.radians, (peri - node, node, inclination))
    u = x * math.cos(arg) - y * math.sin(arg)
    v = x * math.sin(arg) + y * math.cos(arg)
    return (math.cos(node) * u - math.sin(node) * math.cos(inc) * v,
            math.sin(node) * u + math.cos(node) * math.cos(inc) * v, math.sin(inc) * v)


def geocentric(when):
    centuries = (when - dt.datetime(2000, 1, 1, 12)).total_seconds() / (86400 * 36525)
    x, y, z = [j - e for j, e in zip(heliocentric("jupiter", centuries),
                                      heliocentric("emb", centuries))]
    obliquity = math.radians(23.43928)
    distance = math.sqrt(x * x + y * y + z * z)
    declination = math.asin((y * math.sin(obliquity) + z * math.cos(obliquity)) / distance)
    return distance, math.degrees(declination)


# NASA/JPL Horizons, 599 as seen from 500@399, quantities 1,20, ICRF.
# The table starts at 2020-10-22 00 UTC and is spaced by 12 h.
HORIZONS = [
    (291.14491, -22.46151, 5.18588555678441),
    (291.20749, -22.45336, 5.19347945858823),
    (291.27075, -22.44509, 5.20106341680452),
    (291.33468, -22.43671, 5.20863649220279),
    (291.39927, -22.42821, 5.21619826668444),
    (291.46453, -22.41959, 5.22374866055315),
    (291.53044, -22.41086, 5.23128689797856),
    (291.59700, -22.40201, 5.23881221819205),
    (291.66421, -22.39304, 5.24632468650658),
    (291.73205, -22.38396, 5.25382413979033),
    (291.80054, -22.37476, 5.26130973475281),
]


def reference_deflection(ra_deg, dec_deg, distance_au, source_dec_deg):
    source_ra = math.radians(15 * (19 + 28 / 60 + 9.183357 / 3600))
    dra = source_ra - math.radians(ra_deg)
    dec, source_dec = map(math.radians, (dec_deg, source_dec_deg))
    angle = math.acos(math.sin(dec) * math.sin(source_dec)
                      + math.cos(dec) * math.cos(source_dec) * math.cos(dra))
    total = (2 * GM_J_KM3_S2 / (LIGHT_KM_S**2 * AU_KM * distance_au)
             / math.tan(angle / 2) * MICROARCSEC_PER_RAD)
    east = total * math.cos(dec) * math.sin(dra) / math.sin(angle)
    return [total, east]


def signed_ceiling(d1, d3, cap):
    # Check every vertex of the projected-reference box, then every response vertex.
    values = []
    for c1, c3 in itertools.product((-cap, cap), repeat=2):
        for ht1, hc1, ht3, hc3 in itertools.product((0, .75), repeat=4):
            values.append(ht1 * (d1 + c1) - hc1 * c1 - ht3 * (d3 + c3) + hc3 * c3)
    assert d1 > cap and d3 < -cap
    assert math.isclose(max(values), .75 * (d1 - d3 + 2 * cap))
    return max(values)


def run():
    # Covers both observing days with a margin for their sidereal-day labels.
    dates = [dt.datetime(2020, 10, 22) + dt.timedelta(hours=h) for h in range(5 * 24 + 1)]
    eph = [geocentric(instant) for instant in dates]
    distances, declinations = zip(*eph)
    c3_dec = -(20 + 35 / 60 + 43.78454 / 3600)
    # Explicit tolerances on low-order ephemeris, light time and scan interpolation.
    # These are budget assumptions, not certified bounds of JPL's Kepler fit.
    distance_floor = min(distances) - .05
    separation_floor = min(abs(c3_dec - dec) for dec in declinations) - .35
    angle = math.radians(separation_floor)
    alpha = (2 * GM_J_KM3_S2 / (LIGHT_KM_S**2 * AU_KM * distance_floor)
             / math.tan(angle / 2) * MICROARCSEC_PER_RAD)
    # Safe for either projected RA convention or unprojected angular coordinate.
    reference_cap = alpha / math.cos(math.radians(23))
    geometry_readings = [reference_deflection(ra, dec, distance, c3_dec)
                         for ra, dec, distance in HORIZONS]
    for (distance, dec), (_, exact_dec, exact_distance) in zip(eph[::12], HORIZONS):
        assert abs(exact_dec - dec) < .35 and abs(exact_distance - distance) < .05
    cap = 70.0
    assert reference_cap < cap
    d1, d3 = 344.2, -501.1
    observed = d1 - d3 + (-17.0) - (-61.5)
    formal_box = 2 * (20.2 + 19.1)
    ceiling = signed_ceiling(d1, d3, cap)
    headroom = observed - formal_box - ceiling
    assert headroom > 0
    return {
        "source": "Li et al., arXiv:2111.14095, Tables 1-3 and Eqs. 3-4",
        "ephemeris_method": "JPL SSD 1800-2050 Kepler fit; sampled hourly, 2020-10-22 through 27",
        "nominal_earth_jupiter_range_au": [min(distances), max(distances)],
        "nominal_jupiter_dec_range_deg": [min(declinations), max(declinations)],
        "assumed_ephemeris_allowances_deg_au": [.35, .05],
        "conditional_min_separation_deg": separation_floor,
        "conditional_max_abs_reference_ra_uas": reference_cap,
        "horizons_c3_total_and_east_uas_oct23_and25_twelve_hour_samples": [geometry_readings[i] for i in (2, 3, 4, 6, 7, 8)],
        "rounded_reference_cap_uas": cap,
        "jovian_span_c13_uas_after_other_bodies_at_fiducial": observed,
        "jovian_span_c12_uas_shared_target_keep_separate": 841.0 - 138.0 + 73.5,
        "two_formal_width_rectangular_budget_uas": formal_box,
        "no_massless_atom_max_span_at_fiducial_uas": ceiling,
        "remaining_additive_shift_at_fiducial_uas": headroom,
        "allowed_slow_normalization_excess_if_no_other_shift": headroom / ceiling,
        "limiting_reference_cap_after_formal_box_uas": ((observed - formal_box) / .75 - (d1 - d3)) / 2,
        "other_body_fiducial_span_sun_others_uas": [76.7 - 80.8, -.2 - .2],
        "empirical_scope": "conditional on independent Io normalization, positive scan weights with stable target sign or bounded leakage, and residual nuisance budget; no all-data confidence level",
    }

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        verify(result, json.loads((HERE/"independent_results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
