"""Round 3748. Standard-library replay, optionally from the public SQLite/ZIP members."""
import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import sqlite3
import struct
import zipfile
import zlib


HERE = Path(__file__).resolve().parent
DATA_URL = "https://zenodo.org/records/18522131"
SIZE = 8


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def raw_inputs(raw):
    database = raw / "3748_bclm.db"
    con = sqlite3.connect(database.resolve().as_uri() + "?immutable=1", uri=True)
    name, table, completed = con.execute(
        "SELECT name,result_table_name,is_completed FROM runs WHERE run_id=282"
    ).fetchone()
    assert table == "results-13-6"
    sweep_query = """
        SELECT vInstr_Repetition0,vInstr_Target_state0,vInstr_Shot0,
               SUM(vInstr_TUNNEL_CTN-1), COUNT(*),COUNT(DISTINCT vInstr_aESR_freq0)
        FROM "results-13-6" WHERE vInstr_TUNNEL_CTN IS NOT NULL
        GROUP BY vInstr_Repetition0,vInstr_Target_state0,vInstr_Shot0
    """
    hist = [Counter() for _ in range(SIZE)]
    phases = [Counter() for _ in range(3)]
    per_shot = defaultdict(lambda: [0, 0])
    for rep, target, shot, k, n, distinct in con.execute(sweep_query):
        assert n == distinct == 8 and k >= 0 and k == int(k)
        hist[target][int(k)] += 1
        phases[0 if rep <= 10 else 1 if rep <= 20 else 2][int(k)] += 1
        group = per_shot[target, shot]
        group[0] += k
        group[1] += 1
    assert len(per_shot) == 8000
    author_means = [sum(per_shot[t, j][0] / per_shot[t, j][1]
                        for j in range(1, 1001)) / 1000 for t in range(8)]
    con.close()
    members = {
        "down": ("mats", 758921237, "modeling/ionization_shock/sims_data/neutralization_down_matrix.npy"),
        "up": ("mats", 758921237, "modeling/ionization_shock/sims_data/ionization_up_matrix.npy"),
        "meas": ("exp", 687914589, "figures/fig2/transition_matrix_meas.npy"),
    }
    src = {}
    with zipfile.ZipFile(raw / "3748_tail.bin") as z:
        for role, (block, origin, path) in members.items():
            member = z.getinfo(path)
            body = (raw / f"3748_ind_{block}.bin").read_bytes()
            # End-of-central-directory provides the total archive size; the local tail is its suffix.
            tail_origin = 760688994 - (raw / "3748_tail.bin").stat().st_size
            offset = member.header_offset + tail_origin - origin
            assert body[offset:offset+4] == b"PK\x03\x04"
            start = offset + 30 + sum(struct.unpack_from("<HH", body, offset + 26))
            chunk = zlib.decompress(body[start:start + member.compress_size], -15)
            assert zlib.crc32(chunk) == member.CRC
            n_header = struct.unpack_from("<H", chunk, 8)[0]
            meta = ast.literal_eval(chunk[10:10+n_header].decode().strip())
            assert meta == {"descr": "<f8", "fortran_order": False, "shape": (8, 8)}
            flat = struct.unpack_from("<64d", chunk, 10+n_header)
            src[role] = {"path": path, "crc32": f"{member.CRC:08x}",
                         "matrix": [flat[i:i+8] for i in range(0, 64, 8)]}
    max_k = max(max(h) for h in hist)
    return {"source": DATA_URL, "db_member": "data/Queenie_BCLM_202505.db",
            "run_id": 282, "run_name": name, "run_complete_flag": completed,
            "fpga_statistic": "sum over eight distinct frequencies of TUNNEL_CTN - 1, grouped by (repetition,target,shot)",
            "per_target_sweep_histograms_from_k0": [[h[k] for k in range(max_k+1)] for h in hist],
            "repetitions_1_10_11_20_21_histograms": [[h[k] for k in range(max_k+1)] for h in phases],
            "author_equal_shot_target_means": author_means, "members": src}


def identity():
    return [[float(i == j) for j in range(SIZE)] for i in range(SIZE)]


def product(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def normalize_rows(m):
    return [[v/sum(row) for v in row] for row in m]


def power_near_identity(m, power):
    # Generalized binomial converges here because ||T-I||_infty < .01.
    unit = identity()
    diff = [[a-b for a, b in zip(r, s)] for r, s in zip(m, unit)]
    assert max(sum(abs(v) for v in row) for row in diff) < .01
    out = [r.copy() for r in unit]
    term, factor = unit, 1.
    for k in range(1, 17):
        term = product(term, diff)
        factor *= (power-k+1)/k
        for i, row in enumerate(term):
            for j, v in enumerate(row):
                out[i][j] += factor*v
    return out


def moments(hist):
    total = sum(hist)
    mean = sum(i*n for i, n in enumerate(hist))/total
    return {"sweeps": total, "mean": mean,
            "variance": sum((i-mean)**2*n for i, n in enumerate(hist))/total,
            "fraction_zero": hist[0]/total, "fraction_at_least_10": sum(hist[10:])/total}


def summary(matrix):
    shell = [sum(row[j] for i, row in enumerate(matrix) for j in range(SIZE)
                 if abs(i-j) == delta)/SIZE for delta in range(SIZE)]
    return {"uniform_input_flip": sum(shell[1:]), "one_step": shell[1], "two_step": shell[2],
            "abs_jump_ge3": sum(shell[3:]), "flip_by_index": [1.-row[i] for i,row in enumerate(matrix)]}


def reconstruct_counts(m):
    # Author code divided the (initial,final) count array by the 1d outgoing totals.
    # NumPy broadcasts on the final index. Recover the exact integer divisors.
    denoms = [math.lcm(*(Fraction(v/100).limit_denominator(250_000).denominator for v in col))
              for col in zip(*m)]
    counts = [[round(v*denoms[j]/100) for j, v in enumerate(row)] for row in m]
    assert [sum(r) for r in counts] == denoms
    assert max(abs(v-100*counts[i][j]/denoms[j]) for i,r in enumerate(m)
               for j,v in enumerate(r)) < 1e-9
    # 62 repetitions × 8 traces × 998 adjacent label pairs in the original Fig 2 analysis.
    assert sum(denoms) == 62*8*998
    return counts


def calculate(data):
    hists = data["per_target_sweep_histograms_from_k0"]
    overall = [sum(c) for c in zip(*hists)]
    equal_hist = [sum(h[k]/sum(h) for h in hists)/SIZE for k in range(len(overall))]
    members = data["members"]
    raw_product = product(members["down"]["matrix"], members["up"]["matrix"])
    t = normalize_rows(raw_product)
    powers = [identity()]
    for _ in range(1, len(overall)):
        powers.append(product(powers[-1], t))

    def mixed(hist):
        return [[sum(w*pk[i][j] for w, pk in zip(hist, powers))/sum(hist)
                 for j in range(SIZE)] for i in range(SIZE)]

    empirical_mix = mixed(equal_hist)
    exact_mean = moments(equal_hist)["mean"]
    same_mean = power_near_identity(t, exact_mean)
    approximate = power_near_identity(t, 4.47)
    by_target = [mixed(h)[i] for i,h in enumerate(hists)]
    counts = reconstruct_counts(members["meas"]["matrix"])
    observed = normalize_rows(counts)
    mix_summary, obs_summary = summary(empirical_mix), summary(observed)
    rounded_summary, same_summary = summary(approximate), summary(same_mean)
    unnormalized_mean = normalize_rows(power_near_identity(raw_product, 4.47))
    odd_per_event = [sum(v for j, v in enumerate(row) if (i-j) % 2) for i, row in enumerate(t)]
    observed_odd = sum(sum(v for j, v in enumerate(row) if (i-j) % 2) for i, row in enumerate(observed))/SIZE
    odd_bound = max(odd_per_event)*exact_mean
    odd_counts = sum(sum(n for j, n in enumerate(row) if (i-j) % 2) for i, row in enumerate(counts))
    pair_total = sum(map(sum, counts))
    direct_fraction = odd_counts/pair_total
    direct_bound = max(odd_per_event)*moments(overall)["mean"]
    return {
        "cycle_unit": "one complete eight-frequency sweep; qcodes run 282",
        "sample_weighted": moments(overall), "equal_target_weighted_mean": exact_mean,
        "S4_notebook_mean": sum(data["author_equal_shot_target_means"])/SIZE,
        "max_K": len(overall)-1, "target_moments": [moments(h) for h in hists],
        "chronological_blocks": [moments(h) for h in data["repetitions_1_10_11_20_21_histograms"]],
        "max_raw_product_row_defect": max(abs(1-sum(r)) for r in raw_product),
        "raw_vs_normalized_factor_order_max_entry": max(abs(unnormalized_mean[i][j]-approximate[i][j])
                                                         for i in range(8) for j in range(8)),
        "normalized_fractional_at_4_47": rounded_summary, "normalized_fractional_at_S4_exact_mean": same_summary,
        "mixture_empirical_equal_target": mix_summary,
        "mixture_if_preparation_labels_are_incoming_states": summary(by_target),
        "filtered_labels_fig2_counts": counts, "filtered_labels_fig2_summary": obs_summary,
        "modeled_mixture_minus_exact_mean_uniform_flip": mix_summary["uniform_input_flip"]-same_summary["uniform_input_flip"],
        "model_minus_observed_by_absolute_jump": {k: mix_summary[k]-obs_summary[k] for k in
            ("uniform_input_flip","one_step","two_step","abs_jump_ge3")},
        "predictable_any_count_parity_bound": {
            "max_single_event_odd_jump": max(odd_per_event),
            "odd_jump_bound": odd_bound,
            "observed_equal_initial_state_odd": observed_odd,
            "observed_unweighted_total_odd": odd_counts,
            "observed_unweighted_total_pairs": pair_total,
            "observed_unweighted_fraction": direct_fraction,
            "all_pairs_bound_at_sample_weighted_S4_mean": direct_bound,
            "all_pairs_necessary_mean_if_exact_labels": direct_fraction/max(odd_per_event),
            "all_pairs_necessary_mean_endpoint_label_error_if_other_inputs_exact": max(0., direct_fraction-direct_bound)/2,
            "necessary_mean_events_if_exact_parity_labels": observed_odd/max(odd_per_event),
            "necessary_worst_per_event_odd_flip_at_S4_mean": observed_odd/exact_mean,
            "necessary_average_endpoint_parity_mislabel_if_other_inputs_exact": max(0., observed_odd-odd_bound)/2,
        },
        "same_mean_counterexample": {
            "K0_or10": summary(mixed([1-exact_mean/10] + [0.]*9+[exact_mean/10]))["uniform_input_flip"],
            "K4_or5": summary(mixed([0.]*4+[5-exact_mean, exact_mean-4]))["uniform_input_flip"]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, help="raw SQLite, ZIP tail and named range files")
    parser.add_argument("--write-inputs", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ipath, rpath = HERE / "independent_inputs.json", HERE / "independent_results.json"
    if args.raw_dir:
        inputs = json.loads(json.dumps(raw_inputs(args.raw_dir)))
        if args.write_inputs:
            save(ipath, inputs)
        else:
            assert inputs == json.loads(ipath.read_text(encoding="utf-8"))
    else:
        inputs = json.loads(ipath.read_text(encoding="utf-8"))
    results = calculate(inputs)
    if args.check:
        assert results == json.loads(rpath.read_text(encoding="utf-8"))
        print("3748 independent OK")
    else:
        save(rpath, results)
