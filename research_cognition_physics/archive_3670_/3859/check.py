"""Negative-mass dipole walk on the Zhang ten-site tilted chain."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def extract(source):
    from openpyxl import load_workbook

    files = {
        "data_Figure_4.xlsx": "e15e65fd4bdfb4268d64dd995f3df55b",
        "data_Extended_Data_Figure_S6.xlsx": "cac65a2c2b3f7f0560fcaca60922dcc6",
    }
    books = {}
    for name, expected in files.items():
        path = source / name
        assert hashlib.md5(path.read_bytes()).hexdigest() == expected
        books[name] = load_workbook(path, read_only=True, data_only=True)
    fig = books["data_Figure_4.xlsx"]
    s6 = books["data_Extended_Data_Figure_S6.xlsx"]
    n = list(fig["Figure_4_b"].values)[2:]
    count = list(fig["Figure_4_d"].values)[2:]
    sim = list(s6["Figure_S6_a"].values)[2:]
    sim_clock = np.array([r[0] for r in sim])
    # Freeze the original bracketing rows for interpolation and early calibration.
    indices = {0, 1, 2, 3}
    for row in n:
        idx = min(int(np.searchsorted(sim_clock, row[0])), len(sim) - 1)
        indices.update([idx, max(0, idx - 1), min(len(sim)-1, idx+1)])
    assert max(abs(r[2]-1) + abs(r[-1]-1) for r in sim) < 1e-14
    data = {
        "publication": "https://doi.org/10.1038/s41567-024-02702-x",
        "model_and_ms_axis": "https://arxiv.org/pdf/2306.11794",
        "source": "https://zenodo.org/records/13733573",
        "source_md5": files,
        "settings": {"species": "87Rb", "n_sites": 10, "initial": "1111201111",
                     "m_over_kappa_nominal": -4.0, "kappa_over_h_hz": 45,
                     "kappa_over_h_width_hz": 1, "chi_over_kappa": 0},
        "experiment_clock_label": n and list(fig["Figure_4_b"].values)[1][0],
        "s6_grid_size_and_fixed_boundary_occupations": [len(sim), 1, 1],
        "fig4b_rows_t_and_10_site_means": [[r[0], *r[2:]] for r in n],
        "fig4d_rows_t_D_sem": [list(r) for r in count],
        "s6a_numerical_t_and_10_site_means": [[sim[i][0], *sim[i][2:]] for i in sorted(indices)],
    }
    for book in books.values():
        book.close()
    return data


def rounded(value):
    values = np.asarray(value)
    return values.round(9).tolist()


def probabilities(h, times, start):
    values, vectors = np.linalg.eigh(h)
    amplitudes = (np.exp(-1j * np.outer(times, values)) * vectors[start]) @ vectors.T
    p = abs(amplitudes) ** 2
    assert np.allclose(p.sum(axis=1), 1)
    return p


def compute(data):
    links = data["settings"]["n_sites"] - 1
    masks = np.array([b for b in range(1 << links) if not (b & (b << 1))])
    dipoles = (masks[:, None] >> np.arange(links)) & 1
    num = dipoles.sum(axis=1)
    # Ordered masks 1,2,4,... correspond to the left-to-right link positions.
    single = np.where(num == 1)[0]
    assert np.array_equal(masks[single], 1 << np.arange(links))
    center = links // 2
    site0 = single[center]
    adjacency = np.array([[int(b ^ c).bit_count() == 1 for b in masks] for c in masks], float)
    intermediate = np.where((num == 0) | (num == 2))[0]
    v = adjacency[np.ix_(single, intermediate)]
    reduced = (v / (1 - num[intermediate])) @ v.T
    effective = np.diag(np.ones(links - 1), 1) + np.diag(np.ones(links - 1), -1)
    shift = np.full(links, 4 - links)
    shift[[0, -1]] -= 1
    effective += np.diag(shift)
    assert np.array_equal(effective, reduced)

    exp_table = np.array(data["fig4b_rows_t_and_10_site_means"])
    times = exp_table[:, 0]
    counts = np.array(data["fig4d_rows_t_D_sem"])
    assert np.array_equal(times, counts[:, 0])
    measured = np.cumsum(exp_table[:, 1:] - 1, axis=1)[:, :-1]
    assert np.allclose(measured.sum(axis=1), counts[:, 1])
    valid = np.where((counts[:, 1] == 1) & (counts[:, 2] == 0))[0]
    assert np.allclose(times[valid], [0.4, 1.2])
    relative = np.arange(links) - center
    distant = abs(relative) >= 2

    def read(p):
        return {
            "center": rounded(p[:, center]),
            "two_or_more_links_away": rounded(p[:, distant].sum(axis=1)),
            "second_moment_links_squared": rounded(p @ relative ** 2),
        }

    ratio = -2 * data["settings"]["m_over_kappa_nominal"]
    full = ratio * np.diag(num) - adjacency
    obs = {}
    for name, factor in [("printed_x_equals_kappa_t_over_hbar", 1),
                         ("frequency_x_equals_kappa_t_over_h", 2 * np.pi)]:
        p = probabilities(full, times * factor, site0)
        p1 = p[:, single]
        total = p1.sum(axis=1)
        q = p1 / total[:, None]
        approx = probabilities(effective, times * factor / ratio, center)
        obs[name] = {
            "exact_sector_probability_D1": rounded(total[valid]),
            "conditional_D1_in_89_states": read(q[valid]),
            "inclusive_all_pairs_in_89_states": read((p @ dipoles)[valid]),
            "nine_state_second_order": read(approx[valid]),
            "max_TV_conditional_vs_second_order_on_13_times": rounded(
                0.5 * abs(q - approx).sum(axis=1).max()),
        }

    time0, time1 = times[valid]
    center0 = measured[valid[0], center]
    # Identify a root on the explicitly assumed first descent of center probability.
    bracket = [0, 1.15]
    scan = probabilities(effective, np.linspace(*bracket, 201), center)
    assert np.all(np.diff(scan[:, center]) < 0) and scan[-1, center] < center0
    for _ in range(55):
        mid = sum(bracket) / 2
        if probabilities(effective, [mid], center)[0, center] > center0:
            bracket[0] = mid
        else:
            bracket[1] = mid
    phase = sum(bracket) / 2
    calibrated = probabilities(effective, phase * times[valid] / time0, center)
    scaled_hop = phase / time0

    # Strong-gap convergence over equal effective times; conditional shape & sector leakage.
    slow_times = np.linspace(0, 1.0, 101)
    target = probabilities(effective, slow_times, center)
    convergence = []
    for r in (8, 16, 32, 64):
        h = r * np.diag(num) - adjacency
        p = probabilities(h, slow_times * r, site0)[:, single]
        norms = p.sum(axis=1)
        tv = 0.5 * abs(p / norms[:, None] - target).sum(axis=1)
        convergence.append([r, *rounded([max(1 - norms), max(tv)])])

    table = np.array(data["s6a_numerical_t_and_10_site_means"])
    s6 = np.array([np.interp(times[valid], table[:, 0], column) for column in table[:, 1:].T]).T
    s6_d = np.cumsum(s6 - 1, axis=1)[:, :-1]
    # In early S6 synthetic rows, dipoles at link 2 are initially allowed.
    # sqrt(<d2>)/x approaches the phase rate of a unit matrix element as x decreases.
    clock_rates = np.sqrt(np.cumsum(table[1:3, 1:] - 1, axis=1)[:, 1]) / table[1:3, 0]
    nominal = data["settings"]["kappa_over_h_hz"]
    return {
        "dimension_and_neighbor_counts": [len(masks), len(single), round(adjacency[site0].sum())],
        "matrix_second_order_diagonal_in_units_t2_over_detuning": shift.tolist(),
        "model_hz_central_values": {"sqrt_two_J_over_h": nominal, "detuning_over_h": ratio * nominal,
                                    "one_pair_hop_over_h": nominal / ratio},
        "exact_sample_single_pair_source_coordinates": rounded(times[valid]),
        "measured_single_pair_positions": rounded(measured[valid]),
        "measured": read(measured[valid]),
        "two_clock_interpretations": obs,
        "empirical_first_lobe_phase_at_0p4": rounded(phase),
        "empirical_hop_phase_per_source_unit": rounded(scaled_hop),
        "one_point_calibrated_predictions": read(calibrated),
        "one_point_calibrated_full_location_probabilities": rounded(calibrated),
        "one_point_calibrated_TV_vs_empirical_location": rounded(
            abs(calibrated - measured[valid]).sum(axis=1) / 2),
        "strong_gap_r_max_leakage_max_conditional_TV": convergence,
        "s6_inclusive_position_moments_not_independent_measurement": read(s6_d),
        "s6_early_sqrt_link2_population_per_source_unit": rounded(clock_rates),
        "s6_fixed_end_sites_full_grid": data["s6_grid_size_and_fixed_boundary_occupations"],
        "physical_clock_warning": "Preprint Fig4 axis is ms. Final experiment workbook labels hbar/kappa. S6 short-time suggests 2pi rather than 1; raw timestamps and boundary settings have not been transferred from numerical S6 to measurements.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-source", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp, res = HERE / "inputs.json", HERE / "results.json"
    if args.import_source:
        source = extract(args.import_source)
        if args.write:
            inp.write_text(json_text(source), encoding="utf-8")
        else:
            assert source == json.loads(inp.read_text(encoding="utf-8"))
    answer = compute(json.loads(inp.read_text(encoding="utf-8")))
    if args.write:
        res.write_text(json_text(answer), encoding="utf-8")
    else:
        assert answer == json.loads(res.read_text(encoding="utf-8"))
    print("3859 verified: virtual paths, nine/89-state propagation, two single-pair samples")
