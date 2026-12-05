"""Finite-wave-number normal momentum flux of the unitary lithium gas."""
import argparse
import hashlib
import json
from math import asin, cos, degrees, isclose, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify_source(path, data):
    """Verify the published workbook and independently reselect its two rows."""
    from xml.etree import ElementTree as ET
    from zipfile import ZipFile
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["sha256"]:
        raise ValueError("source workbook digest differs")
    x = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with ZipFile(path) as book:
        manifest = ET.fromstring(book.read("xl/workbook.xml"))
        links = {e.get("Id"):e.get("Target") for e in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        def cells(name):
            sheet = next(e for e in manifest.iter(x+"sheet") if e.get("name")==name)
            target = links[sheet.get(rel+"id")]
            loc = target.lstrip("/") if target.startswith("/") else "xl/"+target
            return {c.get("r"):float(c.findtext(x+"v")) for c in ET.fromstring(book.read(loc)).iter(x+"c")
                    if c.get("t", "n")=="n" and c.find(x+"v") is not None}
        density, entropy = cells("Fig4D"), cells("Fig3C")
    assert density["M2"] == entropy["M2"] == data["temperature_column_M"]
    for center, row in zip(data["selection_display_Hz"], data["rows"]):
        available = [(abs(value-center),int(cell[1:]))
                     for cell,value in density.items() if cell[0]=="N"]
        idx = min(available)[1]
        actual = [idx,density[f"N{idx}"],density[f"O{idx}"],density[f"P{idx}"],
                  entropy[f"O{idx}"],entropy[f"P{idx}"]]
        assert entropy[f"N{idx}"] == actual[1]
        assert all(isclose(v,w,rel_tol=1e-13) for v,w in zip(actual,row))


def two_frequencies(data):
    lo,hi = data["rows"]
    ratio = (hi[1]/lo[1])**2
    limits = [ratio*(hi[2]-hi[3])/(lo[2]+lo[3]), ratio*(hi[2]+hi[3])/(lo[2]-lo[3])]
    assert lo[4]-lo[5]>0 and hi[4]+hi[5]<0 and limits[0]>1
    return {"squared_frequency_ratio":ratio,
            "density_ratio":hi[2]/lo[2],
            "stress_quadrature_ratio_in_published_density_normalization":ratio*hi[2]/lo[2],
            "stress_ratio_one_reported_error_rectangle":limits,
            "individual_entropy_marginal_intervals":[[a[4]-a[5],a[4]+a[5]] for a in (lo,hi)]}


def pole(observed_ck, observed_Dk2, k, mass, boltzmann):
    gamma = observed_Dk2 / 2
    omega = sqrt(observed_ck**2 - gamma**2)
    energy = mass * (observed_ck / k)**2 / boltzmann * 1e9
    phase = -2 * asin(gamma / observed_ck)
    return {
        "natural_Hz": observed_ck / (2*pi),
        "oscillation_Hz": omega / (2*pi),
        "amplitude_decay_s_inverse": gamma,
        "stress_over_number_density_kB_nK": energy,
        "real_kB_nK": energy*cos(phase),
        "imaginary_kB_nK": energy*sin(phase),
        "phase_deg_exp_minus_iwt": degrees(phase)
    }


def compact_window():
    # Dimensionless, deliberately nonperiodic trace. No division by its zeros.
    cycles, duration, k, mass = 5, 2.0, 3.0, 1.7
    fundamental = 2*pi/duration
    omega = cycles*fundamental
    components = [(0.5, omega), (-0.25, omega + fundamental),
                  (-0.25, omega - fundamental)]
    exponents = [complex(-0.6, 7.1), complex(-1.8, 12.1)]
    amplitudes = [complex(0.27, 0.12), complex(0.13, -0.04)]

    def read(t):
        import cmath
        n, n2 = 0.45*t+0.3, 0.0
        for s, a in zip(exponents, amplitudes):
            value = a*cmath.exp(s*t)
            n += value.real
            n2 += (s*s*value).real
        w = sum(a*sin(b*t) for a,b in components)
        w2 = -sum(a*b*b*sin(b*t) for a,b in components)
        force = 0.8*cos(omega*t)
        stress = -mass*n2/k**2-force/k
        return (w*stress, -mass*w2*n/k**2, w*force)

    steps = 12000
    sums = [0.,0.,0.]
    for i in range(steps+1):
        weight = 1 if i in (0,steps) else (4 if i % 2 else 2)
        for j, val in enumerate(read(duration*i/steps)):
            sums[j] += weight*val
    direct, by_density, force = [4*x/(3*steps) for x in sums]
    assert abs(direct-by_density)<2e-10 and abs(force)<1e-12
    return {"direct_dimensionless":direct, "from_density":by_density,
            "known_force_quadrature_zero_within_1e_minus12":round(force,12),
            "uniform_density_error_gain_bound":8*mass*(omega**2+fundamental**2/2)/(pi*k**2)}


def calculate(a):
    length = a["box_length_um"]*1e-6
    area = pi*(a["box_radius_um"]*1e-6)**2
    m, kb = a["mass_kg_nominal"], a["kB_J_K"]
    hbar = a["h_Js"]/(2*pi)
    r = a["ringdown"]
    predictions = {}
    for mode in (1, 2):
        k = mode*pi/length
        def evaluate(speed, diff):
            return pole(speed*.001*k, diff*hbar/m*k*k, k, m, kb)
        base = evaluate(r["c_mm_s"],r["diffusivity_hbar_over_m"])
        corners = [evaluate(r["c_mm_s"]+u*r["c_error_mm_s"],
                            r["diffusivity_hbar_over_m"]+v*r["diffusivity_error_hbar_over_m"])
                   for u in (-1,1) for v in (-1,1)]
        base["phase_rectangular_deg"] = [min(p["phase_deg_exp_minus_iwt"] for p in corners),
                                         max(p["phase_deg_exp_minus_iwt"] for p in corners)]
        base["magnitude_rectangular_kB_nK"] = [min(p["stress_over_number_density_kB_nK"] for p in corners),
                                              max(p["stress_over_number_density_kB_nK"] for p in corners)]
        predictions[str(mode)] = base
    n0 = a["spin_components"]*a["number_per_spin_um3"]*1e18
    aux = a["local_heat_S9"]
    localized = pole(2*pi*aux["ck_over_2pi_Hz"],2*pi*aux["Dk2_over_2pi_Hz"],
                     pi/length,m,kb)
    assert abs(predictions["1"]["stress_over_number_density_kB_nK"] -
               predictions["2"]["stress_over_number_density_kB_nK"]) < 1e-12
    output = {"free_poles":predictions,"independent_local_heat_pole_FigS9":localized,
              "author_source_table":two_frequencies(a["author_workbook"]),
              "net_axial_load_N_at_test_density_fraction": {
                  "single_odd":2*area*n0*a["test_density_fraction"]*m*(r["c_mm_s"]*.001)**2,
                  "mirror_even":0.0},
              "finite_window_test":compact_window()}
    return output


def tidy(x):
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    if isinstance(x, float):
        return 0.0 if abs(x)<1e-30 else float(format(x, ".11g"))
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-xlsx", type=Path)
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.source_xlsx:
        verify_source(args.source_xlsx, data["author_workbook"])
    raw = tidy(calculate(data))
    encoded = json.dumps(raw, ensure_ascii=False, indent=2, sort_keys=True)+"\n"
    target = HERE/"results.json"
    if args.check:
        if json.loads(target.read_text(encoding="utf-8")) != raw:
            raise SystemExit("stored and recomputed results differ")
    else:
        target.write_text(encoded, encoding="utf-8")
    print("2600", hashlib.sha256(encoded.encode()).hexdigest()[:12])
