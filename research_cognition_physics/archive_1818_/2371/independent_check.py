"""Check which unknown source spectra cancel with measured segment response kernels."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "independent_response.json"
RESULT = HERE / "independent_results.json"
ARCHIVE_HASH = "d1864113ef517799dfa2192f978b0679e09c5e24748d678569e8463164bde1cc"


def encoding(record):
    return (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def extract(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ARCHIVE_HASH:
        raise ValueError("Expected arXiv:2006.11210v2 source archive")
    with tarfile.open(path, "r:gz") as source:
        member_hashes = {}

        def table(name):
            raw = source.extractfile("anc/" + name).read()
            member_hashes[name] = hashlib.sha256(raw).hexdigest()
            return np.loadtxt(io.BytesIO(raw), delimiter=",")

        segment_map = table("1.1_Osc_SegmentMap.txt")
        names = set(source.getnames())
        selected = []
        for zone in (10, 1):
            active = [int(row[2]) for row in segment_map if int(row[0]) == zone
                      and f"anc/1.4_Osc_Prompt{int(row[2])}.txt" in names
                      and f"anc/1.3_Osc_DetResponse{int(row[2])}.txt" in names]
            index = min(active)
            response = table(f"1.3_Osc_DetResponse{index}.txt")
            assert response.shape == (16, 82) and np.all(response >= 0)
            selected.append({"baseline_group": zone, "active_segment": index,
                             "mid_response": np.round(response[5:8].sum(axis=0), 12).tolist(),
                             "low_response": np.round(response[2:5].sum(axis=0), 12).tolist()})
    return {"source": "https://arxiv.org/src/2006.11210v2", "archive_sha256": digest,
            "member_sha256": member_hashes, "true_energy_edges_MeV": [1.8, 10.0],
            "true_bin_width_MeV": .1, "prompt_bands_MeV": [[1.6, 2.8], [2.8, 4.0]],
            "selection": "Smallest active segment index with recorded data in each selected group",
            "response_rows": selected}


def take_extremes(rows, allowed):
    # For fixed a.x/b.x, the second ratio has a linear program with two equalities.
    # Every optimizer has an equally good solution on one or two true-energy bins.
    a, b, c, d = rows
    assert np.all(b[allowed] > 0) and np.all(c[allowed] > 0)
    points = [(a[i]*d[i]/(b[i]*c[i]), i, i, 0.) for i in allowed]
    for offset, i in enumerate(allowed):
        for j in allowed[offset + 1:]:
            da, db, dc, dd = rows[:, j] - rows[:, i]
            n0, n1, n2 = a[i]*d[i], a[i]*dd + d[i]*da, da*dd
            d0, d1, d2 = b[i]*c[i], b[i]*dc + c[i]*db, db*dc
            coeff = (n2*d1-n1*d2, 2*(n2*d0-n0*d2), n1*d0-n0*d1)
            for root in np.roots(np.trim_zeros(coeff, "f")):
                if abs(root.imag) < 1e-10 and 0 < root.real < 1:
                    t = float(root.real)
                    aa, bb, cc, dd2 = (1-t)*rows[:, i]+t*rows[:, j]
                    points.append((aa*dd2/(bb*cc), i, j, t))

    def show(point):
        value, i, j, t = point
        return {"double_ratio": round(float(value), 9), "indices_zero_based": [int(i), int(j)],
                "fraction_on_second_line": round(float(t), 9)}

    return {"positive_true_bins": len(allowed), "minimum": show(min(points)), "maximum": show(max(points))}


def compute(data):
    far, near = data["response_rows"]
    rows = np.asarray([far["mid_response"], far["low_response"], near["mid_response"], near["low_response"]])
    a, b, c, d = rows
    flat = a.sum()*d.sum()/(b.sum()*c.sum())
    # Compare coefficients on the entire published grid, including exact zeros.
    numerator = np.outer(a, d) + np.outer(d, a)
    denominator = np.outer(b, c) + np.outer(c, b)
    fractional_defect = np.max(np.abs(numerator-flat*denominator))/np.max(np.abs(numerator))
    assert fractional_defect > 1e-4
    gradient = a/a.sum() + d/d.sum() - b/b.sum() - c/c.sum()
    direction = np.sign(gradient)

    def evaluate(x):
        aa, bb, cc, dd = rows @ x
        return round(float(aa*dd/(bb*cc)), 9)

    all_positive = np.flatnonzero((b > 0) & (c > 0))
    energies = 1.85 + .1*np.arange(82)
    central = all_positive[(energies[all_positive] > 3.8) & (energies[all_positive] < 4.8)]
    assert len(central) == 10
    return {"segments_far_near": [far["active_segment"], near["active_segment"]],
            "flat_true_event_spectrum": round(float(flat), 9),
            "quadratic_identity_max_relative_coefficient_defect": round(float(fractional_defect), 9),
            "flat_log_ratio_worst_derivative_for_unit_relative_distortion": round(float(np.linalg.norm(gradient, 1)), 9),
            "flat_with_opposite_ten_percent_bounded_distortions": [evaluate(1 - .1*direction), evaluate(1 + .1*direction)],
            "all_true_bins_with_positive_denominator_rows": take_extremes(rows, all_positive),
            "restricted_true_energy_3p8_to_4p8_MeV": take_extremes(rows, central)}


def verify_count_contrast():
    # The released covariance belongs to baseline-relative residuals, not original counts.
    published = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    energy_scale = (np.asarray(published["ten_baseline_total_subtracted_by_energy"])
                    / np.asarray(published["ten_baseline_total_prediction_by_energy"]))
    counts = np.asarray(published["selected_background_subtracted_IBD"])
    fixed = np.asarray(published["official_null_prediction"])
    projector = np.zeros((4, 3, 9))
    for row, (group, band) in enumerate([(0, 0), (0, 1), (2, 0), (2, 1)]):
        projector[row, group, 3*band:3*band+3] = 1
    p = projector.reshape(4, -1)
    totals = p @ counts.ravel()
    assert np.allclose(totals, [1790.3344, 1461.2234, 1917.9274, 1416.0788])
    weights = np.array([1., -1., -1., 1.]) / (p @ fixed.ravel())
    residual = p @ (counts - fixed*energy_scale).ravel()
    w = weights @ p
    cov = np.asarray(published["matching_submatrix_27_by_27_counts_squared"])
    assert np.isclose(weights @ residual, -.14870068383, rtol=1e-8)
    assert np.isclose(np.sqrt(w @ cov @ w), .08471710114, rtol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-archive", type=Path, help="Rebuild and verify the compressed four-row projection")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.source_archive:
        projection = encoding(extract(args.source_archive))
        if DATA.exists() or args.check:
            assert projection == DATA.read_bytes()
        else:
            with DATA.open("xb") as handle:
                handle.write(projection)
    verify_count_contrast()
    output = encoding(compute(json.loads(DATA.read_text(encoding="utf-8"))))
    if args.check or RESULT.exists():
        assert RESULT.read_bytes() == output
    else:
        with RESULT.open("xb") as handle:
            handle.write(output)
    print("2371 independent", hashlib.sha256(output).hexdigest()[:12])
