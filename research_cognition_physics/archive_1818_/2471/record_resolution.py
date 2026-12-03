"""Check which published argon records identify a signal with three free backgrounds."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
MEMBERS = ("datanobkgsub.txt", "cevnspdf.txt", "brnpdf.txt", "delbrnpdf.txt", "bkgpdf.txt")
AXES = ("energy", "F90", "time")


def rounded(array):
    return np.asarray(array).round(10).tolist()


def extract(path):
    with zipfile.ZipFile(path) as archive:
        blobs = [archive.read("cenns10datarelease2020/Data/" + name) for name in MEMBERS]
    tables = [np.loadtxt(io.BytesIO(blob)) for blob in blobs]
    data = tables[0]
    for table in tables:
        assert table.shape == (960, 4)
        np.testing.assert_array_equal(table[:, :3], data[:, :3])
    assert [len(np.unique(data[:, i])) for i in range(3)] == [12, 8, 10]
    np.testing.assert_array_equal(data[:, 3], np.round(data[:, 3]))
    components = np.column_stack([table[:, 3] for table in tables[1:]])
    assert np.all(components >= 0)
    moments = {}
    for size in range(4):
        for kept in itertools.combinations(range(3), size):
            name = "+".join(AXES[i] for i in kept) or "total"
            if kept:
                _, idx = np.unique(data[:, kept], axis=0, return_inverse=True)
            else:
                idx = np.zeros(len(data), dtype=int)
            signals = np.column_stack([np.bincount(idx, weights=vector) for vector in components.T])
            count = np.bincount(idx, weights=data[:, 3])
            model = signals.sum(axis=1)
            good = model > 0
            columns = np.column_stack((signals[good, 1:], signals[good, 0], count[good]))
            whitened = columns / np.sqrt(model[good, None])
            # A small QR factor preserves all weighted moments without squaring
            # the condition number of nearly parallel background templates.
            factor = np.linalg.qr(whitened, mode="r")
            signs = np.where(np.diag(factor) < 0, -1, 1)
            factor = signs[:, None] * factor
            moments[name] = {
                "groups": len(model),
                "empty_center_groups": int(sum(~good)),
                "counts_outside_center_support": int(sum(count[~good])),
                "whitened_qr_backgrounds_signal_and_candidates": rounded(factor),
            }
    return {"source": "COHERENT CENNS-10, Analysis A; supplied central values, without refitting.",
            "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "member_sha256": {n: hashlib.sha256(b).hexdigest() for n, b in zip(MEMBERS, blobs)},
            "template_order": list(MEMBERS[1:]), "candidate_count": int(sum(data[:, 3])),
            "template_totals": rounded(components.sum(axis=0)), "moments": moments}


def compute(source):
    infos = {}
    for key, row in source["moments"].items():
        factor = np.array(row["whitened_qr_backgrounds_signal_and_candidates"])
        nuisance = factor[:, :3]
        signal = factor[:, 3]
        # Minimize the local Poisson variance with no normalization constraints on the three backgrounds.
        beta = np.linalg.lstsq(nuisance, signal, rcond=1e-12)[0]
        residual = signal - nuisance @ beta
        variance = float(residual @ residual)
        info = variance if variance > 1e-9 else 0.0
        estimate = None
        if info and not row["counts_outside_center_support"]:
            estimate = round(float(residual @ factor[:, 4]) / info, 6)
        infos[key] = {"efficient_information": round(info, 9),
                      "design_sd_in_signal_units": round(1 / np.sqrt(info), 6) if info else None,
                      "observed_linear_estimate_in_signal_units": estimate,
                      "center_support_misses": row["counts_outside_center_support"]}
    full = infos["energy+F90+time"]["efficient_information"]
    for key, entry in infos.items():
        entry["fraction_of_full"] = round(entry["efficient_information"] / full, 8)
        subset = set() if key == "total" else set(key.split("+"))
        for other, value in infos.items():
            superset = set() if other == "total" else set(other.split("+"))
            if subset <= superset:
                assert entry["efficient_information"] <= value["efficient_information"] + 2e-9
    assert infos["total"]["efficient_information"] == 0
    np.testing.assert_allclose(infos["time"]["efficient_information"], 0.148828430683, atol=1e-8)
    return {"candidate_count": source["candidate_count"], "reports": infos}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-zip", type=Path, help="Optionally extract and verify the official central tables")
    options = parser.parse_args()
    stats_path = HERE / "record_moments.json"
    if options.source_zip:
        stats = extract(options.source_zip)
        if options.check:
            if json.loads(stats_path.read_bytes()) != stats:
                raise SystemExit("The official reference data differ from the saved moments")
        else:
            stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    else:
        stats = json.loads(stats_path.read_bytes())
    result = compute(stats)
    target = HERE / "record_results.json"
    if options.check:
        if json.loads(target.read_bytes()) != result:
            raise SystemExit("The saved record comparison differs from the replay")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
