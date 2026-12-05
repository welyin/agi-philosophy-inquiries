"""Pair moving-clock frequencies with recorded source schedules and an independent flat light cone."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def run(d):
    old = HERE.parent/"../archive_1855_1892/1860"
    e = json.loads((old/"results.json").read_bytes())["active_payment"]["inner_local"]
    T = json.loads((old/"inputs.json").read_bytes())["source_clock_duration"]
    nodes, weights = np.polynomial.legendre.leggauss(36)
    time = (1+nodes)*T/2
    dt = weights*T/2
    gamma = d["gamma"]
    ref = d["incoming_frequency"]

    def profile(t):
        return d["rapidity_offset"] + gamma*t

    def pair(t):
        receiver = d["receiver_rapidity_amplitude"]*np.sin(4*t)
        emitter_frequency = 1.4*(1+d["chirp_fraction"]*t)
        outward = emitter_frequency*np.exp(profile(t)-receiver)
        inward = ref*np.exp(receiver)
        return 2*outward*inward/emitter_frequency

    def w_observed(t):
        times = np.asarray(t)[..., None]*(nodes+1)/2
        inverse_frequency_integral = t/2*np.sum(weights/pair(times), axis=-1)
        return pair(t)*inverse_frequency_integral

    W = w_observed(time)
    assert np.max(np.abs(W-np.expm1(gamma*time)/gamma)) < 1e-12
    rate0 = .5*np.exp(-d["rapidity_offset"])
    def radius(t):
        return d["r0"]+rate0*np.expm1(-gamma*t)/gamma
    def slope(t):
        return -rate0*np.exp(-gamma*t)
    # G-opt/8pi from measured area endpoints and first slope, independent of source.
    geometry = (-radius(T)*w_observed(T)*slope(T) + (radius(T)**2-radius(0)**2)/2
                + np.sum(dt*W*slope(time)**2))
    assert abs(float(geometry)) < 2e-13
    x = time/T
    rows = []
    for name, beta_density in (("front_loaded", 12*x*(1-x)**2),
                               ("back_loaded", 12*x*x*(1-x))):
        power = e*beta_density/T
        assert abs(float(np.sum(dt*power))-e) < 1e-15
        energy_moment = float(np.sum(dt*W*power))
        rows.append({"schedule": name, "same_proper_payment": e,
                     "source_clock_first_moment": round(float(np.sum(dt*time*power)), 13),
                     "from_frequency_pair": round(energy_moment, 13)})
    assert rows[1]["from_frequency_pair"] > rows[0]["from_frequency_pair"]
    # Same endpoint frequencies, different responses to a midpoint event.
    mid = T/2
    def bump(t):
        return np.exp(.3*np.sin(np.pi*t/T)**2)
    w_mid = float(mid*bump(mid)*np.sum(weights/bump(mid*(1+nodes)/2))/2)
    assert abs(w_mid-mid) > .1 and abs(bump(T)-bump(0)) < 1e-14
    return {"round": 2776, "geometry": "flat accelerated wireless source, model test",
            "flat_optical_integral_over_8pi": round(float(geometry), 11) or 0.,
            "clock_and_energy_inputs_from_1860": rows,
            "same_endpoint_frequency_midpoint_weights": [mid, round(w_mid, 9)]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    payload = (json.dumps(run(inputs), indent=2, ensure_ascii=False)+"\n").encode("utf8")
    out = HERE / "results.json"
    if args.check:
        assert out.read_bytes() == payload
    else:
        out.write_bytes(payload)
    print(HERE.name, "main", hashlib.sha256(payload).hexdigest()[:12])
