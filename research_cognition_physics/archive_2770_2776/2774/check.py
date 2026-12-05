"""Compare boundary Killing receipts with each actual null-sheet crossing."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def run(i):
    width, tau, E = i["width"], i["tau"], i["energy"]
    M, x0, hold = i["mass"], i["receive_x"], i["release_lab_delay"]
    a, b, initial = i["a"], i["b"], i["initial_time"]
    # Absorb at (0,x0), coast with the impulse, then release the same photon.
    v = E/(M+E)
    xf = x0+v*hold
    t_in, t_out = -x0, hold+width-xf
    legs = [(initial, 0, x0, 0, M, 0), (t_in, 0, 0, 1, E, E),
            (0, hold, x0, v, M+E, E), (hold, 20, xf, 0, M, 0),
            (hold, t_out, xf, 1, E, E)]
    rows = []
    for s in (-1, 1):
        for intercept in (tau, tau-3, tau-1):
            direct = 0
            for t0, t1, position, speed, energy, px in legs:
                if abs(1-s*speed) < 1e-13:
                    continue
                t = (intercept+s*(position-speed*t0))/(1-s*speed)
                if t0 < t < t1:
                    direct += (a+b*(t-intercept))*(energy-s*px)
            wall = M*(a+b*s*x0)
            for t, x, sign in ((t_in, 0, 1), (t_out, width, -1)):
                if t < intercept+s*x:
                    wall += sign*E*((a+b*s*x)-s*(a+b*(t-intercept)))
            assert abs(direct-wall) < 1e-12
            rows.append({"s": s, "intercept": intercept, "material_flux": round(direct, 8),
                         "from_walls": round(wall, 8)})
    x = np.linspace(-1, 1, 6401)
    phi = (1-x*x)**4
    deriv2 = -8*(1-x*x)**3+48*x*x*(1-x*x)**2
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    moments = [float(integrate(weight*deriv2, x)) for weight in (np.ones_like(x), x, x*x)]
    assert abs(moments[0]) < 1e-10 and abs(moments[1]) < 1e-12
    assert abs(moments[2]-2*float(integrate(phi, x))) < 1e-10
    return {"round": 2774, "two_sheets_multiple_arrivals": rows,
            "hidden_constant_linear_quadratic_moments": [round(z, 9) for z in moments]}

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
