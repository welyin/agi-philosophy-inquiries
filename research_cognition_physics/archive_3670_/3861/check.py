"""Reconstruct simultaneous Bragg spectra from author vector coordinates."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
EPS = "Counting_fig_1_BW.eps"
SHA256 = "69da489e0f2227ef2277b2763610682cb08a1f76f039aaffe9bdd2a492948a4f"


def dump(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def from_author_bundle(path):
    with tarfile.open(path) as archive:
        eps = archive.extractfile(EPS).read()
    assert hashlib.sha256(eps).hexdigest() == SHA256
    source = eps.decode("latin1")
    axes = {
        "x_negative": [[582, -20], [1497, -12]],
        "x_positive": [[1878, 12], [2793, 20]],
        "y": [[465, 10000], [1176, 0], [1887, -10000]],
    }
    for x in [582, 1497, 1878, 2793]:
        assert f"{x} 2065 m\n{x} 2031 l" in source
    for y in [465, 1176, 1887]:
        assert f"582 {y} m\n616 {y} l" in source
    for label in ("-20", "-12", "12", "20", "-1x10", "0", "1x10"):
        assert f"({label})[" in source
    # Begin at the first atom circle, stop before the legend rectangle.
    plot = source[source.index("811 943 31 0 360  a"):source.index("1958 475 m")]
    atoms = re.findall(r"^(\d+) (\d+) 31 0 360  a$", plot, flags=re.M)
    vertices = re.findall(r"^(\d+) (\d+) m\n(\d+) (\d+) l\n(\d+) (\d+) l\ncp$", plot, flags=re.M)
    segments = re.findall(r"^(\d+) (\d+) m\n(\d+) (\d+) l\nst", plot, flags=re.M)
    caps = []
    for line in segments:
        x1, y1, x2, y2 = map(int, line)
        if x2 - x1 == 34 and y1 == y2:
            caps.append(((x1 + x2) // 2, y1))
    assert len(atoms) == len(vertices) == 19 and len(caps) == 38
    rows = []
    for i, ((x, y), triangle) in enumerate(zip(atoms, vertices)):
        x, y = int(x), int(y)
        peak_x, apex, right, base, left, other_base = map(int, triangle)
        top, bottom = caps[2*i:2*i+2]
        assert top[0] == bottom[0] == peak_x == x and base == other_base
        assert right - left == 81 and base - apex == 70
        assert abs((top[1] + bottom[1])/2 - (apex + 2*base)/3) < 1
        rows.append([x, y, apex, base, top[1], bottom[1]])
    return {
        "paper": "https://doi.org/10.1103/PhysRevA.83.033615",
        "author_source_bundle": "https://arxiv.org/src/1012.1574",
        "member": EPS, "sha256_member": SHA256,
        "apparatus": {"isotope": "85Rb", "condensate_population": 55000,
                      "q_per_micrometre": 16, "optical_wavelength_nm": 780,
                      "h_Js": 6.62607015e-34},
        "coordinates": axes,
        "row_layout": ["x", "atom_circle_center_y", "photon_triangle_apex_y",
                       "photon_triangle_base_y", "shot_bar_top_y", "shot_bar_bottom_y"],
        "rows_author_order": rows,
        "grouping": "Use every marker. Freeze positive-frequency scale, then test negative frequencies. Two nominally identical positive frequencies are retained.",
    }


def fmt(a):
    return np.asarray(a).round(8).tolist()


def calculate(data):
    coord = data["coordinates"]
    x, atom_y, top_vertex, base, top, bottom = np.array(data["rows_author_order"]).T
    freq = np.empty(len(x))
    for mask, side in [(x < 1700, "x_negative"), (x >= 1700, "x_positive")]:
        (x1, f1), (x2, f2) = coord[side]
        freq[mask] = f1 + (x[mask] - x1) * (f2-f1) / (x2-x1)
    (y1, n1), (zero_y, _), (y2, n2) = coord["y"]
    scale = (n1 - n2) / (y2-y1)
    atoms = (zero_y - atom_y) * scale
    light = (zero_y - (top + bottom)/2) * scale
    width = (bottom - top) * scale / 2
    vertex_light = (zero_y - (top_vertex + 2 * base)/3) * scale
    assert np.all(atoms*light > 0) and len(set(x)) == 18
    grouped = {}
    for name, mask in [("positive", freq > 0), ("negative", freq < 0)]:
        a, l, w = abs(atoms[mask]), abs(light[mask]), width[mask]
        leave_one = (l.sum() - l) / (a.sum() - a)
        # One vector-coordinate unit allowed per plotted value; no experimental errors here.
        vect = len(a) * scale
        grouped[name] = {
            "points": len(a), "summed_abs_atom_count": fmt(a.sum()),
            "summed_abs_photon_count": fmt(l.sum()),
            "ratio_light_over_atoms": fmt(l.sum()/a.sum()),
            "ratio_range_rounding_one_vector_unit": fmt([
                (l.sum()-vect)/(a.sum()+vect), (l.sum()+vect)/(a.sum()-vect)]),
            "range_omitting_any_single_point": fmt([leave_one.min(), leave_one.max()]),
            "unit_slope_rmse_excitations": fmt(np.sqrt(np.mean((a-l)**2))),
            "rms_residual_in_photon_bar_units": fmt(np.sqrt(np.mean(((a-l)/w)**2))),
            "nominal_ratio_se_from_independent_photon_shot_noise_only": fmt(np.linalg.norm(w)/a.sum()),
        }
    pos = freq > 0
    k = light[pos].sum() / atoms[pos].sum()
    target = abs(atoms[~pos]).sum()
    predicted = k * target
    obs = abs(light[~pos]).sum()
    peak = int(np.argmax(abs(atoms)))
    hbar = data["apparatus"]["h_Js"] / (2*np.pi)
    impulse = hbar * data["apparatus"]["q_per_micrometre"] * 1e6
    return {
        "group_results": grouped,
        "positive_to_negative": {
            "fitted_scale_positive_only": fmt(k),
            "predicted_sum_abs_weak_beam_excess_negative": fmt(predicted),
            "observed_sum_abs_weak_beam_excess_negative": fmt(obs),
            "fraction_short_of_prediction": fmt(1 - obs/predicted),
        },
        "all_points_same_sign": int(np.count_nonzero(atoms*light > 0)),
        "all_unit_slope_rmse": fmt(np.sqrt(np.mean((atoms-light)**2))),
        "max_bar_midpoint_vs_triangle_centroid_excitations": fmt(np.max(abs(light-vertex_light))),
        "one_eps_unit_excitations": fmt(scale),
        "momentum_per_net_transfer_kg_m_per_s": float(impulse),
        "largest_atom_point": {"frequency_khz": fmt(freq[peak]), "atom_count": fmt(atoms[peak]),
                              "weak_light_count": fmt(light[peak]), "weak_light_shot_width": fmt(width[peak]),
                              "atom_inferred_impulse_kg_m_per_s": float(atoms[peak]*impulse),
                              "photon_inferred_impulse_kg_m_per_s": float(light[peak]*impulse)},
        "rows_frequency_khz_signed_atoms_signed_photons_photon_shot_width": fmt(
            np.column_stack([freq, atoms, light, width])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--import-source", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = p.parse_args()
    src, dest = HERE / "inputs.json", HERE / "results.json"
    if args.import_source:
        result = from_author_bundle(args.import_source)
        if args.write:
            src.write_text(dump(result), encoding="utf-8")
        else:
            assert result == json.loads(src.read_text(encoding="utf-8"))
    output = calculate(json.loads(src.read_text(encoding="utf-8")))
    if args.write:
        dest.write_text(dump(output), encoding="utf-8")
    else:
        assert output == json.loads(dest.read_text(encoding="utf-8"))
    print("3861 verified: 19 simultaneous atom/light pairs and their 38 bar endpoints")
