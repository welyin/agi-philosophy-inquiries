"""Use the frozen Higgs heat kernel to test a finite-dimensional measurement inequality."""
import argparse
import json
import math
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def witness(coefficient, power):
    x = coefficient / power
    purity = math.exp(-1.5 * x)
    third = math.exp(-8 * x / 3)
    return purity, third, (1 - 3 * purity + 2 * third) / 6

def same_entropy_qubit(entropy):
    # Binary entropy is strictly increasing on (0, 1/2).
    low, high = 0.0, 0.5
    for _ in range(70):
        q = (low + high) / 2
        s = -q * math.log(q) - (1 - q) * math.log1p(-q)
        if s < entropy:
            low = q
        else:
            high = q
    q = (low + high) / 2
    purity = q**2 + (1 - q)**2
    third = q**3 + (1 - q)**3
    assert abs(1 - 3 * purity + 2 * third) < 1e-14
    return {"excited_population": q, "purity": purity, "third_moment": third}

def calculate():
    cfg = read(HERE / "inputs.json")
    base = (HERE / cfg["reference"]).resolve()
    old = read(base)
    integrate = run_path(str(base.with_name("check.py")))["integrals"]
    full = old["proper_time_band_in_inverse_mass_squared"]
    small = cfg["small_band"]
    assert full[0] <= small[0] < small[1] <= full[1]
    out = {}
    for name, rect in old["rectangles_in_inverse_higgs_mass"].items():
        for band_name, band, power in (
            ("full", full, cfg["integer_power_full_band"]),
            ("subband", small, 1),
        ):
            spectral = integrate(rect, band, old["integration_cells"], old["max_positive_winding"])
            terms = list(spectral.values())
            coefficient = sum(term["estimate"] for term in terms) / 2
            low, high = (sum(term["bounds"][i] for term in terms) / 2 for i in (0, 1))
            p, t, probability = witness(coefficient, power)
            p_low, t_high = witness(high, power)[0], witness(low, power)[1]
            upper = (1 - 3 * p_low + 2 * t_high) / 6 + 2e-14
            assert low <= coefficient <= high and probability <= upper < 0
            row = {"coefficient": coefficient, "coefficient_interval": [low, high],
                   "orders": [power, 2 * power, 3 * power], "normalized_purity": p,
                   "normalized_third": t, "antisymmetric_weight": probability,
                   "weight_upper": upper}
            if band_name == "subband":
                err = cfg["individual_raw_moment_error_small_band"]
                row["upper_with_moment_errors"] = upper + 5 * err / 6
                row["equal_entropy_qubit"] = same_entropy_qubit(2 * coefficient)
                assert row["upper_with_moment_errors"] < 0
            out[f"{name}_{band_name}"] = row
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    file = HERE / "results.json"
    result = calculate()
    if checking:
        saved = read(file)
        for key, row in result.items():
            assert saved[key].keys() == row.keys()
            for field, value in row.items():
                if isinstance(value, dict):
                    assert saved[key][field].keys() == value.keys()
                    values = [(v, saved[key][field][k]) for k, v in value.items()]
                elif isinstance(value, list):
                    values = list(zip(value, saved[key][field], strict=True))
                else:
                    values = [(value, saved[key][field])]
                assert all(math.isclose(x, y, rel_tol=1e-12, abs_tol=3e-14) for x,y in values)
        assert result.keys() == saved.keys()
    else:
        file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, row in result.items():
        print(key, row["weight_upper"])
