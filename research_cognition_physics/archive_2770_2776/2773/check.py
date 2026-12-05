"""Integrate individual mass-shell legs, and separately time-stamped boundary receipts."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(d):
    width, energy = d["width"], d["energy"]
    rows = []
    for f in d["fixtures"]:
        mass, x0, hold = f["mass"], f["absorb_at"], f["hold"]
        speed = energy/(mass+energy)
        shift = speed*hold
        assert 0 < x0 < x0+shift < width
        delay = hold-shift
        results = []
        for direction in (1, -1):
            free = energy*(1-direction)**2*(x0 + (width-x0-shift))
            loaded_minus_blank = ((mass+energy-direction*energy)**2/(mass+energy)-mass)*hold
            results.append(free+loaded_minus_blank)
        assert abs(results[0]+energy*delay) < 1e-12
        assert abs(results[1]-energy*(4*width+3*delay)) < 1e-12
        assert abs(mass*shift-energy*delay) < 1e-12
        rows.append({"mass": mass, "delay": round(delay, 9), "site_shift": round(shift, 9),
                     "full_minus_empty_null_integrals": [round(v, 9) for v in results]})

    events = []
    weighted_delay = 0
    for frac, t, wait in zip(d["fractions"], d["times"], d["delays"], strict=True):
        part = frac*energy
        weighted_delay += frac*wait
        events.extend([(t, 0, part), (t+width+wait, width, -part)])
    last = max(t for t, _, _ in events)+1
    stored = sum((last-t)*p for t, _, p in events)
    stress = -sum(x*p for _, x, p in events)
    assert abs(stored-energy*(width+weighted_delay)) < 1e-12
    assert abs(stress-energy*width) < 1e-12
    return {"round": 2773, "full_material": rows, "two_packet_boundary_check": {
        "energy_time_integral": round(stored, 9), "stress_integral": round(stress, 9),
        "weighted_extra_delay": round(weighted_delay, 9)}}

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
