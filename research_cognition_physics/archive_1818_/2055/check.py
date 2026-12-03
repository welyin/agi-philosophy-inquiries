"""Published timing parameters, a mass-free light/orbit comparison, and its blind direction."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
MODEL = INPUT["relative_response_model"]


def bounds(row, key, widths):
    mean, error = row[key]
    return mean - widths * error, mean + widths * error


def shape(row, widths):
    values = bounds(row, "shape", widths)
    if row["shape_kind"] == "log":
        values = tuple(-math.expm1(-value) for value in values)
    assert 0 < values[0] <= values[1] <= 1
    return values


def velocity_proxy(pb, ecc, om):
    # k is the advance in turns per orbit. Orbital period and year both in days.
    return (1 - ecc**2) * pb * om / (3 * 360 * INPUT["julian_year_days"])


def invert_advance(proxy, f):
    # b + f*b**2 = proxy; use the positive, numerically stable root.
    return 2 * proxy / (1 + math.sqrt(1 + 4 * f * proxy))


def forecast(orbit, propagation, widths, higher):
    p0, p1 = bounds(orbit, "pb_days", widths)
    x0, x1 = bounds(orbit, "x_s", widths)
    e0, e1 = bounds(orbit, "ecc", widths)
    w0, w1 = bounds(orbit, "om_deg_yr", widths)
    s0, s1 = shape(propagation, widths)
    assert 0 <= e0 <= e1 < 0.30
    rem = MODEL["unmodelled_advance_abs_max_deg_yr"] if higher else 0
    lo = velocity_proxy(p0, e1, w0-rem)
    hi = velocity_proxy(p1, e0, w1+rem)
    if higher:
        # Eq. (12), all positive mass ratios: 0 <= f <= 11 for e < .30.
        # Eq. (19): 35/12 <= 3-X_A*X_B/3 <= 3.
        lo, hi = invert_advance(lo, 11), invert_advance(hi, 0)
        lo *= 1 + (35/12) * lo
        hi *= 1 + 3 * hi
    return (1e6*x0*lo/s1, 1e6*x1*hi/s0)


def quotient(observed, predicted):
    return observed[0]/predicted[1], observed[1]/predicted[0]


def compare(orbit, propagation):
    result = {}
    for widths in (0, 1, 2):
        measured = bounds(propagation, "range_us", widths)
        lo = forecast(orbit, propagation, widths, higher=False)
        pn = forecast(orbit, propagation, widths, higher=True)
        result[str(widths)] = {
            "measured_range_us": measured, "leading_range_us": lo,
            "measured_over_leading": quotient(measured, lo),
            "PN_enclosure_range_us": pn, "range_factor_enclosure": quotient(measured, pn)
        }
    return result


def blindness(row):
    n = 2*math.pi/(row["pb_days"][0]*INPUT["day_s"])
    b = velocity_proxy(row["pb_days"][0], row["ecc"][0], row["om_deg_yr"][0])
    trial = MODEL["blind_scale_example"]
    s = shape(row, 0)[0]
    xb = n*row["x_s"][0]/(s*math.sqrt(b))
    optical_scale = row["range_us"][0]*1e-6/(b**1.5*xb/n)

    def effective_response(b, xb, scale):
        tm = b**1.5/n
        return [s*math.sqrt(b)*xb/n, scale*optical_scale*tm*xb,
                scale*3*b/(1-row["ecc"][0]**2)]

    one = effective_response(b, xb, 1)
    two = effective_response(b/trial, xb*math.sqrt(trial), trial)
    assert max(abs(v/w-1) for v,w in zip(one,two)) < 1e-14
    return {"displayed_quantities": ["x_s","r_s","k_turn_per_orbit"],
            "model_1": one, "model_2": two, "second_mass_time_over_first": trial**-1.5,
            "companion_fractions": [xb, xb*math.sqrt(trial)],
            "range_scales": [optical_scale, trial*optical_scale],
            "advance_scales": [1, trial]}


def rounded(obj):
    if isinstance(obj, float):
        return float(format(obj, ".12g"))
    if isinstance(obj, (tuple, list)):
        return [rounded(v) for v in obj]
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    return obj


def calculate():
    old, new, other = (INPUT["systems"][k] for k in
                       ["J0737_Kramer","J0737_Hu","B1534_Fonseca"])
    first = compare(old, old)
    foreign = compare(other, other)
    ratio = quotient(foreign["2"]["range_factor_enclosure"], first["2"]["range_factor_enclosure"])
    first_coefficient = first["0"]["measured_over_leading"][0]
    cross = {}
    for width in ("0", "1", "2"):
        target = foreign[width]["PN_enclosure_range_us"]
        coefficient = first[width]["range_factor_enclosure"]
        cross[width] = [target[0]*coefficient[0], target[1]*coefficient[1]]
    assert first["2"]["range_factor_enclosure"][1] < MODEL["range_scale_trial"]
    assert ratio[0] < 1 < ratio[1]
    return rounded({"round":INPUT["round"], "J0737_16yr":first,
                    "J0737_old_orbit_trimmed_MeerKAT_propagation":compare(old,new),
                    "B1534_free_DD":foreign,
                    "B1534_forecast_from_J0737_coefficient_us":cross,
                    "B1534_cross_central_leading_us":first_coefficient*foreign["0"]["leading_range_us"][0],
                    "B1534_over_J0737_coefficient_two_boxes":ratio,
                    "leading_null_direction":blindness(old)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = (json.dumps(calculate(), indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        assert json.loads(dest.read_bytes()) == json.loads(body)
    else:
        dest.write_bytes(body)
    print(hashlib.sha256(body).hexdigest()[:12])
