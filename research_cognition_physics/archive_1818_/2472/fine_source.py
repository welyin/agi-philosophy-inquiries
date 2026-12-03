"""Reconstruct the finite-contrast interval from public fine-bin moments."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.request
import zipfile

import numpy as np

from check import paid_projection


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "2471"
ORDER = 8


def extract(raw):
    prior = json.loads((REFERENCE / "record_moments.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != prior["archive_sha256"]:
        raise ValueError("Unrecognized public source")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        columns = []
        for name in prior["template_order"]:
            data = archive.read("cenns10datarelease2020/Data/" + name)
            assert hashlib.sha256(data).hexdigest() == prior["member_sha256"][name]
            table = np.loadtxt(io.BytesIO(data))
            if columns:
                np.testing.assert_array_equal(table[:, :3], labels)
            else:
                labels = table[:, :3]
            columns.append(table[:, 3])
    spectrum = np.column_stack(columns)
    n = np.array(prior["template_totals"])
    settings = json.loads((HERE / "inputs.json").read_bytes())
    slots = settings["opportunities"]
    eta = settings["branch_contrast"]
    rows = prior["moments"]["energy+F90+time"]["whitened_qr_backgrounds_signal_and_candidates"]
    _, _, beta = paid_projection(rows, n, slots)
    base = spectrum.sum(axis=1)
    diff = spectrum[:, 0] - spectrum[:, 1:] @ beta
    base = np.r_[base, slots - sum(base)]
    diff = np.r_[diff, -sum(diff)]
    score = diff / base
    assert min(base) > 0 and np.max(np.abs(eta * score)) < 1
    loss = math.fsum(base * (eta * score) ** 2 / (1 + np.sqrt(1 - (eta * score) ** 2)))
    return {"archive_sha256": prior["archive_sha256"], "active_marks": len(score) - 1,
            "maximum_absolute_relative_direction": round(float(max(abs(score))), 8),
            "moment_sums": [round(math.fsum(base * score ** (2 * k)), 10) for k in range(1, ORDER + 1)],
            "direct_960_marks_plus_return_visibility": round(math.exp(slots * math.log1p(-loss / slots)), 10)}


def verify(snapshot, settings, predictions):
    eta, slots = settings["branch_contrast"], settings["opportunities"]
    moments = snapshot["moment_sums"]
    np.testing.assert_allclose(moments[0],
                               predictions["designs"]["energy+F90+time"]["fixed_inventory_information"],
                               rtol=0, atol=1e-7)
    coefficient, loss, rounding = 0.5, 0.0, 0.0
    for k, moment in enumerate(moments, start=1):
        multiplier = coefficient * eta ** (2 * k)
        loss += multiplier * moment
        rounding += multiplier * 5.1e-11
        coefficient *= (2 * k - 1) / (2 * (k + 1))
    zmax = (eta * (snapshot["maximum_absolute_relative_direction"] + 5.1e-9)) ** 2
    tail = coefficient * eta ** (2 * ORDER) * (moments[-1] + 5.1e-11) * zmax / (1 - zmax)
    lower = math.exp(slots * math.log1p(-(loss + rounding + tail) / slots))
    upper = math.exp(slots * math.log1p(-(loss - rounding) / slots))
    direct = snapshot["direct_960_marks_plus_return_visibility"]
    assert lower - 5.1e-11 <= direct <= upper + 5.1e-11
    time_record = predictions["designs"]["energy+F90+time"]["same_settings_time_record"]
    coarse = time_record["full_history_overlap"]
    assert coarse > upper
    return {"certified_lower": math.floor(lower * 1e10) / 1e10,
            "certified_upper": math.ceil(upper * 1e10) / 1e10,
            "direct_fine_readout": direct, "same_settings_time_readout": coarse,
            "same_settings_fidelity_erasing_fine_before_read":
                time_record["balanced_pair_return"], "same_settings_fidelity_with_permanent_fine_page":
                round((1 + direct) / 2, 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="Verify the original collaboration release in memory")
    source.add_argument("--source-zip", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "fine_moments.json"
    if args.download or args.source_zip:
        if args.download:
            url = json.loads((REFERENCE / "inputs.json").read_bytes())["source"]
            with urllib.request.urlopen(url, timeout=25) as response:
                raw = response.read(3000000)
        else:
            raw = args.source_zip.read_bytes()
        snapshot = extract(raw)
        if args.check:
            if json.loads(path.read_bytes()) != snapshot:
                raise SystemExit("Fine-bin moments do not match the source")
        else:
            path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf8")
    else:
        snapshot = json.loads(path.read_bytes())
    result = verify(snapshot, json.loads((HERE / "inputs.json").read_bytes()),
                    json.loads((HERE / "results.json").read_bytes()))
    target = HERE / "fine_results.json"
    if args.check:
        if json.loads(target.read_bytes()) != result:
            raise SystemExit("Fine comparison changed")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
