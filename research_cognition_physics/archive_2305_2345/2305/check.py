"""Offline Table 1 replay. Fixed two-level population maps and held-out Ramsey tests."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calibrated(row, omega):
    temperature, _, _, y, width, _ = row
    x = omega / temperature
    z = math.tanh(x / 2)
    return dict(T=temperature, x=x, z=z, y=y, width=width,
                up=x*(1+z)/2, down=-x*(1-z)/2)


def unital_bounds(rows, widths):
    low, high = 0., 1.
    for r in rows:
        scale = r["x"] * r["z"]
        low = max(low, (r["y"] - widths*r["width"]) / scale)
        high = min(high, (r["y"] + widths*r["width"]) / scale)
    return [low, high]


def candidates(rows, widths):
    """Vertices of unit square cut by every measured heat strip."""
    planes = [(-1.,0.,0.), (1.,0.,1.), (0.,-1.,0.), (0.,1.,1.)]
    for r in rows:
        u, v = r["up"], r["down"]
        planes.extend([(u,v,r["y"]+widths*r["width"]),
                       (-u,-v,-r["y"]+widths*r["width"])])
    vertices = []
    for (u,v,r), (s,t,k) in itertools.combinations(planes, 2):
        det = u*t - v*s
        if abs(det) < 1e-15:
            continue
        a, b = (r*t - v*k)/det, (u*k - r*s)/det
        if all(c*a+d*b <= bound+2e-14 for c,d,bound in planes):
            vertices.append((a,b))
    return vertices


def least_width(rows, unital):
    def feasible(widths):
        if unital:
            low, high = unital_bounds(rows, widths)
            return low <= high
        return bool(candidates(rows, widths))
    low, high = 0., 10.
    assert feasible(high) and not feasible(low)
    for _ in range(52):
        mid = (low+high)/2
        if feasible(mid):
            high = mid
        else:
            low = mid
    return high


def reading(z, a, b, angle):
    up, down = (1+z)*a/2, (1-z)*b/2
    return 1-up-down + up*cmath.exp(-1j*angle) + down*cmath.exp(1j*angle)


def evaluate(data):
    freq = abs(data["couplings_cycles_per_s"]["AR"])
    omega = math.tau*freq
    raw = data["table1"]
    rows = [calibrated(r, omega) for r in raw]
    assert len(rows) == 13 and all(i["T"] < j["T"] for i,j in zip(rows,rows[1:]))
    train, hot = rows[:-1], rows[-1]
    x, z, y, error = (hot[k] for k in ("x","z","y","width"))
    def predicted_heat(pair):
        return hot["up"]*pair[0] + hot["down"]*pair[1]
    fits = {}
    for widths in (1,2):
        s_bounds = unital_bounds(train, widths)
        points = sorted(candidates(train, widths), key=predicted_heat)
        assert points and s_bounds[0] <= .5 <= s_bounds[1]
        witnesses = [points[0],points[-1]]
        fits[str(widths)] = dict(unital_s=s_bounds,
            unital_y=[x*z*s for s in s_bounds], all_maps_y=list(map(predicted_heat, witnesses)),
            all_maps_endpoint_transition_pairs=witnesses,
            measured_y=[y-widths*error,y+widths*error])
    s0, s1 = fits["1"]["unital_s"]
    d, dd = y/x, error/x
    sh = d/z
    a, b = (.5+d)/(1+z), (.5-d)/(1-z)
    assert 0 <= a <= 1 and 0 <= b <= 1 and 0 <= sh <= 1
    for up,down in [(a,b),(sh,sh),(.5,.5),(.2,.9)]:
        half = reading(z,up,down,math.pi)
        quarter = reading(z,up,down,math.pi/2)
        assert abs((2*quarter.real-1)-half.real) < 1e-14 and abs(half.imag) < 1e-14
        assert abs((1-quarter.real-quarter.imag)/(1+z)-up) < 1e-14
        assert abs((1-quarter.real+quarter.imag)/(1-z)-down) < 1e-14
    assert abs(reading(z,a,b,math.pi/2).imag+d) < 1e-15
    assert abs(reading(z,sh,sh,math.pi/2).imag+d) < 1e-15
    assert fits["1"]["all_maps_y"][1] < y-error < fits["2"]["all_maps_y"][1]
    assert fits["2"]["unital_y"][1] < y-2*error
    return dict(angular_gap_per_second=omega,
        CNOT_ideal_heat_by_nominal_temperature={str(r["T"]):r["x"]*r["z"]/2 for r in rows},
        held_out_T=hot["T"], x=x,z=z, training_and_holdout=fits,
        all_13_minimum_common_width_multiplier={key:least_width(rows,val) for key,val in
            [("unital",True),("all_population_maps",False)]},
        effective_counting_time_ms=dict(quarter_period=1000/(4*freq),half_period=1000/(2*freq)),
        quarter_Y_unital_from_training=[s0*z,s1*z],
        half_X_unital_from_training=[1-2*s1,1-2*s0],
        quarter_Y_implied_by_held_mean=[d-dd,d,d+dd],
        probability_of_either_jump_allowed_by_held_center=[abs(d),1-abs(z-d)],
        alternate_hot_unital_s=sh,
        alternate_hot_unital_half_X=[1-2*(d+dd)/z,1-2*sh,1-2*(d-dd)/z],
        alternate_hot_nonunital_ab=[a,b],alternate_hot_nonunital_half_X=reading(z,a,b,math.pi).real,
        printed_one_width_gap_vs_all_fixed_maps=(y-error)-fits["1"]["all_maps_y"][1])


def tidy(value):
    if isinstance(value, dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [tidy(v) for v in value]
    return round(value, 11) if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    result = tidy(evaluate(source))
    payload = (json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    dest = HERE/"results.json"
    if args.check:
        if dest.read_bytes() != payload:
            raise SystemExit("Saved output differs from replay")
    else:
        dest.write_bytes(payload)
    print("2305", hashlib.sha256(payload).hexdigest()[:12])
