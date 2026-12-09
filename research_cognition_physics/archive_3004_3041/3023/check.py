"""Run fixed BBN networks or check the compact published abundance comparison offline."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs.json"
RESULTS = HERE / "results.json"


def configurations(inp):
    for chi in inp["chi_menu_small"]:
        yield f"chi_{chi:g}", (1 + chi) / 2, 0, "small"
    yield "zero_plus_early_radiation_compensation", 0.5, 43 / 7, "small"
    for chi in (0, 0.9):
        yield f"chi_{chi:g}_electron_trace", (1 + chi) / 2, 0, "small"
    for network in ("large", "small_parthenope"):
        for chi in (0, 1):
            yield f"chi_{chi}_{network}", (1 + chi) / 2, 0, network


def d_targets(inp):
    d, err = inp["D_over_H_times_1e5_center_width"]
    frac = inp["stress_test_fractional_allowances_D_Y"][0]
    return [(d-err)/(1+frac), d-err, d, d+err, (d+err)/(1-frac)]


def electron_trace_table(chi, points=1201, quad=90):
    """Ideal photon/electron entropy and conserved massive-electron trace (MeV^4)."""
    import numpy as np
    t = np.geomspace(1e-5, 100.0, points)
    u, w = np.polynomial.legendre.leggauss(quad)
    x, w = (u+1)*25, w*25
    mass = 0.51099895
    m = mass/t[:, None]
    energy = np.sqrt(x*x + m*m)
    occupation = np.exp(-energy)/(1 + np.exp(-energy))
    common = 2/math.pi**2 * occupation * (x*x*w)
    rho_e = np.sum(common*energy, axis=1)
    pressure_e = np.sum(common*x*x/(3*energy), axis=1)
    # Direct trace avoids cancellation in the hot limit.
    trace = np.sum(common*m*m/energy, axis=1)*t**4
    entropy_over_T3 = 4*math.pi**2/45 + rho_e + pressure_e
    a = 1/(t*entropy_over_T3**(1/3))
    # Integral from a to infinity. At Tmin the pair density is negligible.
    saddle = (a[:-1]*trace[:-1]+a[1:]*trace[1:])/2
    integral = np.r_[0.0, np.cumsum((a[:-1]-a[1:])*saddle)]
    f = (1+chi)/2
    response = (1-chi)*integral/(2*f*a*a)
    return t, response


def run_network(wheel, inp):
    if sys.version_info[:2] != (3, 12) or os.name != "nt":
        raise RuntimeError("The registered wheel requires Windows x64, CPython 3.12.")
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != inp["wheel_sha256"]:
        raise RuntimeError("Upstream wheel digest mismatch")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        with zipfile.ZipFile(wheel) as packed:
            packed.extractall(work)
        package = Path(work) / "primat"
        sys.path.insert(0, str(package))
        import _primat_c
        data = str(package / "data")
        tables = {}
        for label, gravity, dark_radiation, network in configurations(inp):
            params = {"GN": gravity * inp["GN0_SI"], "DeltaNeff": dark_radiation,
                      "network": network}
            extra = {}
            if label.endswith("electron_trace"):
                t, density = electron_trace_table(2*gravity-1)
                extra = {"extra_rho_T": t.tolist(), "extra_rho_val": density.tolist()}
            def evaluate(omega):
                res = _primat_c.run_bbn(dict(params, Omegabh2=omega), data, **extra)
                return [omega, 1e5*res["DoH"], res["He4oH"], res["YPBBN"],
                        res["YPCMB"], res["Neff"]]

            table = []
            left, right = evaluate(0.004), evaluate(0.05)
            for target in d_targets(inp):
                lo, hi = left, right
                assert hi[1] < target < lo[1]
                # Root finding reads deuterium only. Never examine the held-out data.
                for _ in range(24):
                    u = math.log(lo[1]/target) / math.log(lo[1]/hi[1])
                    omega = math.exp(math.log(lo[0])*(1-u) + math.log(hi[0])*u)
                    row = evaluate(omega)
                    if abs(row[1] - target) < 4e-5:
                        break
                    if row[1] > target:
                        lo = row
                    else:
                        hi = row
                assert abs(row[1] - target) < 4e-5, (label, target, row)
                table.append([float(f"{v:.12g}") for v in row])
            tables[label] = table
    return tables


def y_to_Y(ratio):
    return 4*ratio/(1+4*ratio)


def distance(a, b):
    return max(0.0, a[0]-b[1], b[0]-a[1])


def calculate(inp):
    import numpy as np
    temps, coarse = electron_trace_table(0, 1201, 90)
    _, fine = electron_trace_table(0, 2401, 128)
    convergence = float(np.max(np.abs(coarse-fine[::2])/temps**4))
    assert convergence < 2.1e-5
    frac = inp["stress_test_fractional_allowances_D_Y"][1]
    y_lbt, ey_lbt = inp["LBT_IV_y_number_center_width"]
    lbt = [y_to_Y(y_lbt-ey_lbt), y_to_Y(y_lbt+ey_lbt)]
    em, em_lo, em_hi = inp["EMPRESS_XV_Y_center_minus_plus"]
    empress = [em-em_lo, em+em_hi]
    rows = {}
    for key, gravity, radiation, network in configurations(inp):
        table = inp["finite_network_rows"][key]
        assert len(table) == 5
        for row, target in zip(table, d_targets(inp)):
            assert abs(row[1] - target) < 4.1e-5
            assert min(row) > 0 and abs(row[5] - (3.044 + radiation)) < 0.001
        assert all(table[i][0] > table[i+1][0] for i in range(4))
        Ys = [y_to_Y(r[2]) for r in table]
        assert all(Ys[i] > Ys[i+1] for i in range(4))
        broadened = [min(Ys)*(1-frac), max(Ys)*(1+frac)]
        rows[key] = {
            "gravity_ratio": gravity, "delta_neff": radiation, "network": network,
            "calibrated_Omegabh2": table[2][0],
            "calibrated_Omegabh2_divided_by_gravity_ratio": table[2][0]/gravity,
            "astro_Y": Ys[2], "number_y": table[2][2],
            "D_measurement_only_Y": [Ys[3], Ys[1]],
            "Y_in_declared_nuclear_stress_box": broadened,
            "LBT_measured_minus_prediction": y_to_Y(y_lbt)-Ys[2],
            "EMPRESS_measured_minus_prediction": em-Ys[2],
            "min_gap_to_LBT_box": distance(broadened, lbt),
            "min_gap_to_EMPRESS_box": distance(broadened, empress),
        }
    fixed = rows["chi_1"]
    off = rows["chi_0"]
    compensated = rows["zero_plus_early_radiation_compensation"]
    trace_shift = rows["chi_0_electron_trace"]["astro_Y"]-off["astro_Y"]
    assert trace_shift > 0
    assert off["min_gap_to_LBT_box"] > .04 and off["min_gap_to_EMPRESS_box"] > .04
    assert fixed["min_gap_to_LBT_box"] == 0
    assert abs(compensated["astro_Y"] - fixed["astro_Y"]) > .002
    return {
        "LBT_Y_from_number_center": y_to_Y(y_lbt),
        "LBT_one_width_box": lbt, "EMPRESS_one_width_box": empress,
        "D_targets_used_in_order": d_targets(inp), "predictions": rows,
        "fully_compensated_G_zero_chi_exact_proxy": "G_BBN/G0=2 at chi=0 gives the identical input expansion and network as G_BBN/G0=1 at chi=1 when physical baryon density, rates and radiation are held equal.",
        "early_compensation_late_H_squared_ratio_ideal_decoupling": 0.5*(1+(7/8)*(4/11)**(4/3)*(43/7)/(1+3*(7/8)*(4/11)**(4/3))),
        "Y_offset_early_compensation_minus_GR_after_D_conditioning": compensated["astro_Y"] - fixed["astro_Y"],
        "electron_trace_Y_shift_at_zero_pressure_weight": trace_shift,
        "electron_trace_grid_max_change_in_density_over_T4": round(convergence, 10),
    }


def main():
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--regenerate", type=Path, metavar="ORIGINAL_WHEEL")
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp = json.loads(INPUTS.read_text(encoding="utf-8"))
    if args.regenerate:
        inp["finite_network_rows"] = run_network(args.regenerate, inp)
        INPUTS.write_text(json.dumps(inp, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    result = calculate(inp)
    if args.write or args.regenerate:
        RESULTS.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    else:
        assert result == json.loads(RESULTS.read_text(encoding="utf-8"))
        print("3023: finite-network inputs, deuterium-conditioned helium and pressure competitors checked")


if __name__ == "__main__":
    main()
