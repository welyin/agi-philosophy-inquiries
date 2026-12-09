"""Independent checks on chip-wide mechanical frequencies and the mass-only hypothesis."""
import argparse
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def verify_source(path, inputs):
    assert sha256(path.read_bytes()).hexdigest() == inputs["workbook_sha256"]
    with ZipFile(path) as z:
        for j, captured in zip([3, 4], inputs["FigS1b"]):
            rows = ElementTree.fromstring(z.read(f"xl/worksheets/sheet{j}.xml")).findall(".//{*}row")
            raw = [[float(c.findtext("{*}v")) for c in row[:2]] for row in rows[1:]]
            assert raw == captured


def evaluate():
    data = json.loads((HERE / "chip_dispersion_inputs.json").read_text(encoding="utf8"))
    device = json.loads((HERE / data["device_inputs"]).read_text(encoding="utf8"))
    total = data["total_devices"]
    left, aggregate = data["FigS1b"]
    assert [v[0] for v in left] == [v[0] for v in aggregate]
    n_a = [round(x[1] * total) for x in left]
    n_b = [round(x[1] * total) - na for x, na in zip(aggregate, n_a)]
    for table in (left, aggregate):
        assert all(abs(v * total - round(v * total)) < 1e-8 for _, v in table)
    assert min(n_b) >= 0 and sum(n_a) == data["sample_A"] and sum(n_a + n_b) == total
    edges = [1000 * x[0] for x in left]  # MHz
    width = (edges[-1] - edges[0]) / (len(edges) - 1)
    assert max(abs(hi-lo-width) for lo, hi in zip(edges, edges[1:])) < 1e-8
    edges.append(edges[-1] + width)
    mass = data["masses_u"]
    frac = data["natural_fractions"]
    mean_mass = sum(m*p for m, p in zip(mass, frac))
    sigma_mass = sqrt(sum(p*(m-mean_mass)**2 for m, p in zip(mass, frac)))
    reference = 1000 * data["design_reference_frequency_upper_GHz"]
    single_atom_sd = reference * sigma_mass / (2*mean_mass)
    example_mass = device["design_controls"]["local_effective_mass_example_fg"]
    n_design = example_mass * 1e-18 / (mean_mass * data["atomic_mass_unit_kg"])
    summaries = {}
    for arm, counts in zip("AB", (n_a, n_b)):
        n = sum(counts)
        centers = [(lo+hi)/2 for lo, hi in zip(edges, edges[1:])]
        mean = sum(v*c for v, c in zip(centers, counts)) / n
        midpoint_sd = sqrt(sum(c*(x-mean)**2 for c, x in zip(counts, centers)) / (n-1))
        # min over the unknown location within each histogram bin and over the fitted mean.
        low, high = edges[0], edges[-1]
        for _ in range(80):
            test = (low + high) / 2
            clipped = [min(max(test, lo), hi) for lo, hi in zip(edges, edges[1:])]
            if sum(c*(test-x) for c, x in zip(counts, clipped)) > 0:
                high = test
            else:
                low = test
        nearest_sd = sqrt(sum(c*(x-test)**2 for c, x in zip(counts, clipped)) / (n-1))
        threshold = (single_atom_sd / nearest_sd)**2
        summaries[arm] = dict(number=n, midpoint_sample_sd_MHz=midpoint_sd,
                              min_admissible_sample_sd_MHz=nearest_sd,
                              expected_variance_match_max_participating_atoms=threshold,
                              markov_tail_bound_at_design_mass=threshold/n_design)
    freq_a, freq_b = (1000 * device["device_frequencies_GHz"][i] for i in "AB")
    mlo, mhi = data["normal_atomic_weight_interval"]
    max_split = freq_a * (sqrt(mhi/mlo)-1)
    needed_mass_difference = mean_mass * (1 - (freq_a/freq_b)**2)
    return dict(mean_natural_mass_u=mean_mass, natural_single_atom_sd_u=sigma_mass,
                fitted_bin_width_MHz=width, sample=summaries, design_atom_lower_bound=n_design,
                design_max_rms_frequency_Hz=1e6*single_atom_sd/sqrt(n_design),
                uniform_natural_composition_max_split_MHz=max_split,
                actual_pair_split_MHz=freq_b-freq_a,
                uniform_mass_contrast_required_u_if_A_has_natural_mean=needed_mass_difference)


def check(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            check(a[key], b[key])
    else:
        assert isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--source-xlsx", type=Path)
    args = cli.parse_args()
    if args.source_xlsx:
        verify_source(args.source_xlsx, json.loads((HERE / "chip_dispersion_inputs.json").read_text(encoding="utf8")))
    result = evaluate()
    if args.check:
        check(result, json.loads((HERE / "chip_dispersion_results.json").read_text(encoding="utf8")))
        print("3742 actual 283 devices, isotope dispersion and homogeneous composition checked")
    else:
        print(json.dumps(result, indent=2))
