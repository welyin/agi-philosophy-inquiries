"""Audit the printed clocks and the independent low-density mixture construction."""
import argparse
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def exact(value):
    return Fraction(str(value))


def equations(rows, rhs):
    """Solve a possibly overdetermined system on a proposed vertex support."""
    a = [list(row) + [value] for row, value in zip(rows, rhs)]
    n = len(a[0]) - 1
    for col in range(n):
        piv = next((j for j in range(col, len(a)) if a[j][col]), None)
        if piv is None:
            return None
        a[col], a[piv] = a[piv], a[col]
        a[col] = [v / a[col][col] for v in a[col]]
        for j in range(len(a)):
            if j != col:
                scale = a[j][col]
                a[j] = [v - scale * b for v, b in zip(a[j], a[col])]
    if any(row[-1] for row in a[n:]):
        return None
    x = [row[-1] for row in a[:n]]
    return x if min(x) >= 0 else None


def calculate(data):
    mg = data["Mg_Al"]
    meta = data["comparison"]
    rows = {name: [exact(row[0]), exact(row[2]), exact(row[3])]
            for name, row in mg["pure"].items()}
    aim = [Fraction(1), exact(meta["chosen_total_pressure_nPa"]),
           exact(meta["chosen_weighted_TD_magnitude"])]

    def measures(w):
        p = {k: frac * rows[k][0] for k, frac in w.items() if frac}
        return {
            "reorder_contribution_over_measured_rate": sum(w.values()),
            "total_pressure_nPa": sum(p.values()),
            "partial_pressures_nPa": p,
            "weighted_TD_in_1e_minus19": -sum(v * rows[k][1] for k, v in w.items()),
            "sum_phase_allowances_in_1e_minus19": sum(v * rows[k][2] for k, v in w.items())
        }

    examples = {}
    for name, fractions in meta["nominal_models"].items():
        record = measures({k: Fraction(v) for k, v in fractions.items()})
        assert [record["reorder_contribution_over_measured_rate"],
                record["total_pressure_nPa"], -record["weighted_TD_in_1e_minus19"]] == aim
        examples[name] = record

    extremes = []
    for n in range(1, len(aim) + 1):
        for names in combinations(rows, n):
            mat = [[Fraction(1)] * n] + [[rows[k][col] for k in names] for col in (0, 1)]
            sol = equations(mat, aim)
            if sol is not None:
                p = measures(dict(zip(names, sol)))["partial_pressures_nPa"]
                extremes.append(p.get("H2", Fraction(0)))
    span = [min(extremes), max(extremes)]
    assert span == [0, Fraction(57, 8)]
    lab = data["Clements"]
    wait = lab["correlation_approx_wait_h"]
    run = lab["ZDT_Ca_Al"]
    dt = run["wall_time_h"]
    n = run["reported_hydrides"]
    table = mg["Table_I_in_1e_minus19"]
    return {
        "2019_checks": {
            "full_over_step_barrier_pressure": data["Ca_Al"]["full_pressure_nPa"] /
                                              data["Ca_Al"]["approx_pressure_nPa"],
            "pressure_combined_percent_from_rounded_components":
                math.sqrt(sum(v*v for v in mg["relative_pressure_uncertainty_percent_components"])),
            "TD_unweighted_over_line_center_magnitude":
                table["TD_no_suppression"][0]/table["TD_suppressed"][0],
            "phase_allowance_unweighted_over_weighted":
                table["phase_widths"][0]/table["phase_widths"][1]},
        "nominal_low_density_examples": examples,
        "sharp_H2_partial_nPa": span,
        "H2_fraction_of_total_at_max": span[1]/aim[1],
        "chemical_check_later_runs": {
            "approx_ratio_Mg_rate_to_Ca_rate_correlation_spectroscopy":
                wait["Ca_Al"]/wait["Mg_Al"],
            "expected_ZDT_count_if_Ca_wallclock_hazard_transfers": dt/wait["Ca_Al"],
            "reported_ZDT_count": n,
            "events_per_wallclock_hour": n/dt,
            "poisson_probability_exactly_observed_if_transferred_constant_hazard":
                math.exp(-dt/wait["Ca_Al"])*(dt/wait["Ca_Al"])**n/math.factorial(n)}
    }


def printable(obj):
    if isinstance(obj, dict):
        return {k: printable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [printable(v) for v in obj]
    if isinstance(obj, (Fraction, float)):
        return round(float(obj), 10)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    values = printable(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    wire = json.dumps(values, indent=2) + "\n"
    destination = HERE/"results.json"
    if checking:
        if values != json.loads(destination.read_text(encoding="utf8")):
            raise SystemExit("results.json differs from calculation")
        print("2179 OK", hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        destination.write_text(wire, encoding="utf8")
