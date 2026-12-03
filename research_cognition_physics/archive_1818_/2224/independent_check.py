"""Reproduce the hydrostatic observables and the four-sample isotope test."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ONE = F(1)
PPM = F(10**6)
# Atom percentages listed by Gibin et al., Table I, in 28, 29, 30 order.
ATOMS = {
    "28": ("99.983", ".014", ".003"),
    "29": ("2.15", "97.58", ".27"),
    "30": (".70", ".62", "98.68"),
    "nat": ("92.23", "4.67", "3.10"),
}
MASS = tuple(map(F, ("27.97692653465", "28.97649466490", "29.973770136")))


def solve(matrix, target):
    rows = [list(row) + [value] for row, value in zip(matrix, target)]
    for j in range(len(rows)):
        pivot = next(i for i in range(j, len(rows)) if rows[i][j])
        rows[pivot], rows[j] = rows[j], rows[pivot]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(len(rows)):
            if i != j:
                rows[i] = [x - rows[i][j] * y for x, y in zip(rows[i], rows[j])]
    return [row[-1] for row in rows]


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def compositions():
    atoms = {s: [F(p)/100 for p in val] for s, val in ATOMS.items()}
    assert all(sum(row) == 1 for row in atoms.values())
    mean = {s: dot(row, MASS) for s, row in atoms.items()}
    w = {s: [x*m/mean[s] for x, m in zip(row, MASS)] for s, row in atoms.items()}
    rich = [w[s] for s in ("28", "29", "30")]
    coef = solve(zip(*rich), w["nat"])
    assert sum(coef) == 1 and min(coef) > 0
    # Given differences from the same common acceleration reference g0.
    contrast = [[w[s][i] - w["28"][i] for i in (1, 2)] for s in ("29", "30")]
    inverse = list(zip(*(solve(contrast, col) for col in ((ONE,F(0)),(F(0),ONE)))))
    amplification = [sum(abs(x) for x in row) for row in inverse]
    # The single measured natural-minus-28 composition would be exactly blind.
    difference = [w["nat"][i]-w["28"][i] for i in (1, 2)]
    hidden29 = F("-0.000001233")
    hidden30 = -hidden29*difference[0]/difference[1]
    hidden = [F(0), hidden29, hidden30]
    held = {s: dot(w[s],hidden)-dot(w["28"],hidden) for s in w}
    assert held["nat"] == 0 and held["29"] < 0 < held["30"]
    f = {s: 1 + F(".001")/m for s,m in mean.items()}
    assert dot(coef, [f[s] for s in ("28","29","30")]) == f["nat"]
    return {"mass_fractions":w, "natural_force_from_three_weights":coef,
            "inverse_error_row_sums":amplification,
            "pure_30_delta_hiding_pure_29_delta":hidden30,
            "example_contrast_per_28_gravity_ppm":{s:v*PPM for s,v in held.items()},
            "fixed_per_nucleus_nat_over_enriched_minus_one_ppm":(f["nat"]/f["28"]-1)*PPM}


def run():
    data = compositions()
    # Only a nominal geometry here. Neither the quoted mass of the hollow
    # transfer artefact nor its cavity volume was used in the 2007 abstract.
    shell_fraction = F(".996")
    anomaly = data["fixed_per_nucleus_nat_over_enriched_minus_one_ppm"]/PPM
    new_shell_fraction = shell_fraction/(1+anomaly)
    assert new_shell_fraction*(1+anomaly) == shell_fraction
    # A retrospective cross-check on the same travelling sphere, tables 7.1–7.3.
    lab = {"PTB":("1000.030579","429.366677","2329.0829"),
           "NRC":("1000.030580","429.368505","2329.0730")}
    computed = {}
    for key,(m,vol,density) in lab.items():
        rho = F(m)*1000/F(vol)
        computed[key] = rho
        assert abs(rho - F(density)) < F(".00015")
    m0,v0,_ = map(F,lab["PTB"])
    m1,v1,_ = map(F,lab["NRC"])
    assert (m1/m0)/(v1/v0) == computed["NRC"]/computed["PTB"]
    return {"compositions":data,
            "float_2007":{
                "printed_relative_difference_magnitude_ppm":F(".64"),
                "standard_width_ppm":F(".10"),
                "calibrated_density_kg_m3":F("2320.08031"),
                "density_standard_width_ppm":F(".00040")/F("2320.08031")*PPM,
                "illustrative_cavity_fraction_shift_per_outer_volume_ppm":
                    (shell_fraction-new_shell_fraction)*PPM,
                "relative_cavity_fraction_shift_ppm":
                    (shell_fraction-new_shell_fraction)/(1-shell_fraction)*PPM,
                "three_percent_of_a_ppm_target_relative_to_2007":F(".03")/F(".10")},
            "traveller_2023":{
                "mass_NRC_minus_PTB_microgram":(m1-m0)*10**6,
                "volume_NRC_minus_PTB_mm3":(v1-v0)*1000,
                "density_computed_kg_m3":computed,
                "density_fractional_difference_ppm":
                    (computed["NRC"]/computed["PTB"]-1)*PPM}}


def serial(x):
    if isinstance(x, dict):
        return {k:serial(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)):
        return [serial(item) for item in x]
    return float(format(float(x), ".12g"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = serial(run())
    raw = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(path.read_bytes())
        print("2224 independent hydrostatics and four crystals PASS",
              hashlib.sha256(raw.encode()).hexdigest()[:12])
    else:
        path.write_text(raw, encoding="utf-8")
