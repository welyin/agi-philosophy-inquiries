"""Independent radial integration, fixed-angular-momentum curvature and period test."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def propagate(y, log_ratio, steps=2048):
    def dy(value):
        return -4 * value / (1 - value)
    dt = log_ratio / steps
    for _ in range(steps):
        first = dy(y)
        second = dy(y + dt * first / 2)
        third = dy(y + dt * second / 2)
        fourth = dy(y + dt * third)
        y += dt * (first + 2*second + 2*third + fourth) / 6
    return y


def scaled_potential(x, y0):
    y = propagate(y0, math.log(x), 16)
    angular_momentum_sq = 2*y0 / (1 - 4*y0 + y0**2)
    # Subtract the constant rest-energy term analytically before differencing.
    return (-y + (1-y)*angular_momentum_sq / x**2) / y0


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    moons = {name: (r, p) for name, r, p, _ in data["moons"]}
    r0, p0 = moons[data["calibration"]]
    v_over_c = 2*math.pi*r0*1000 / (data["day_s"]*p0*data["c_m_per_s"])
    y0 = v_over_c**2 / (2 + v_over_c**2)
    periods = {}
    for moon in data["holdout"]:
        radius, published = moons[moon]
        x = radius / r0
        y = propagate(y0, math.log(x))
        predicted = p0*x*math.sqrt((1-y)*y0 / ((1-y0)*y))
        periods[moon] = {"period_d": predicted, "ratio": predicted/published}
        assert predicted > 1.95*published
    curvatures = {}
    for y in (y0, 0.01, 0.1, 0.2, 0.265):
        q = 1 - 4*y + y**2
        assert q > 0
        expected = 8*(y**2 - 6*y - 1)/((1-y)*q)
        estimates = []
        for step in (0.0002, 0.0001):
            fd = (scaled_potential(1+step,y) + scaled_potential(1-step,y)
                  - 2*scaled_potential(1,y)) / step**2
            assert fd < 0 and math.isclose(fd, expected, rel_tol=1.5e-5)
            estimates.append(fd)
        curvatures[str(y)] = {"analytic": expected, "central_differences": estimates}
    return {"round":3058, "periods_from_RK4":periods,
            "curvature_r2_Vpp_over_y":curvatures,
            "subsonic_timelike_circular_upper_y":2-math.sqrt(3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    computed = run()
    path = HERE/"independent_results.json"
    if check:
        saved = json.loads(path.read_text(encoding="utf8"))
        for name, fields in computed["periods_from_RK4"].items():
            for field, value in fields.items():
                assert math.isclose(value,saved["periods_from_RK4"][name][field],rel_tol=1e-10)
        for y, fields in computed["curvature_r2_Vpp_over_y"].items():
            saved_row = saved["curvature_r2_Vpp_over_y"][y]
            assert math.isclose(fields["analytic"],saved_row["analytic"],rel_tol=1e-12)
            for a,b in zip(fields["central_differences"],saved_row["central_differences"],strict=True):
                assert math.isclose(a,b,rel_tol=1e-7)
        print("3058 independent orbital stability OK")
    else:
        path.write_text(json.dumps(computed,indent=2)+"\n",encoding="utf8")
