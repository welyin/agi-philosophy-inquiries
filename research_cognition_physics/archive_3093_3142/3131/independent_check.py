"""Angular momentum modulo three, graphene mode partners and hBN angular holdouts."""
import argparse
import cmath
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = "https://zenodo.org/api/records/17339273/files/Data%20Repository.zip/content"
ARCHIVE_MD5 = "40db939ac6f291092f91ac46dc089113"
MEMBER = "Data Repository/Figure 3/a/exp_data.txt"
MEMBER_SHA256 = "298b3ba017f686a341006f183cac828816b4d05b3dd1c7f628c3ddb5a678f593"
# Measured signed amplitudes at 0, 15, ..., 345 degrees, rounded to 1e-6.
AMPLITUDES = [10.645610, 7.115492, -.857187, -8.023337, -9.984787, -6.215238,
              .607638, 6.113999, 8.624157, 5.586960, -.566097, -5.870994,
              -7.206981, -4.964831, .605586, 5.650577, 8.358194, 5.738633,
              -.356992, -5.803846, -8.344485, -6.246490, .324186, 6.496976]


def fetch_source():
    with urlopen(ARCHIVE, timeout=40) as handle:
        data = handle.read()
    if hashlib.md5(data).hexdigest() != ARCHIVE_MD5:
        raise ValueError("deposit checksum mismatch")
    return ZipFile(io.BytesIO(data))


def graphene():
    groups = []
    for strain, plus, minus in [(2.3, 165.3, 75.8), (1.9, 53.6, 140.)]:
        predicted = (plus+90) % 180
        err = (minus-predicted+90) % 180-90
        groups.append({"strain_percent": strain, "fit_Gplus_extinction_deg": plus,
                       "predicted_Gminus_extinction_deg": predicted, "observed_Gminus_extinction_deg": minus,
                       "signed_residual_deg": err})
    return groups


def group_and_polarization():
    r1 = np.diag([1., -1.])
    r2 = np.array([[0., -1.], [-1., 0.]])
    e = {s: np.array([1,1j*s])/math.sqrt(2) for s in [-1,1]}
    channels = []
    for incoming in [-1,1]:
        for outgoing in [-1,1]:
            vals = [abs(np.vdot(e[outgoing], r@e[incoming]))**2 for r in (r1,r2)]
            channels.append({"fixed_z_input": incoming, "fixed_z_output": outgoing,
                             "orthogonal_mode_sum": sum(vals)})
    aliased = {}
    for n in [3,6]:
        theta = 2*math.pi/n
        aliased[str(n)] = abs(cmath.exp(2j*theta)-cmath.exp(-1j*theta))
    assert aliased["3"] < 1e-12 and abs(aliased["6"]-2) < 1e-12
    return {"Raman_channels_arbitrary_scale": channels, "character_gap_plus2_minus1": aliased}


def heterodyne():
    angles = np.radians(np.arange(24)*15)
    y = np.array(AMPLITUDES)
    train = np.arange(24) % 2 == 0
    test = ~train
    candidates = {}
    for order in [1,2,3]:
        design = np.stack([np.ones(24),np.cos(order*angles),np.sin(order*angles)],axis=1)
        coeff = np.linalg.lstsq(design[train], y[train], rcond=1e-10)[0]
        predicted = design[test] @ coeff
        candidates[str(order)] = {
            "test_rmse": np.sqrt(np.mean((y[test]-predicted)**2)),
            "offset_cos_sin": list(coeff), "train_rank": int(np.linalg.matrix_rank(design[train], tol=1e-10)),
            "test_sign_hits": int(np.sum(np.sign(y[test]) == np.sign(predicted)))}
        if order == 3:
            candidates[str(order)]["design_prediction_45deg"] = float(predicted[1])
            candidates[str(order)]["withheld_measured_45deg"] = float(y[3])
    return {"source": "https://doi.org/10.5281/zenodo.17339273",
            "member": MEMBER, "member_sha256": MEMBER_SHA256, "scan_count": len(y),
            "even_train_odd_holdout_order": [1,2,3], "fits": candidates}


def tidy(obj):
    if isinstance(obj, dict):
        return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [tidy(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return round(float(obj),8)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-source", action="store_true")
    parser.add_argument("--source-table", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.source_table:
        with fetch_source() as arc:
            raw = arc.read(MEMBER)
            assert hashlib.sha256(raw).hexdigest() == MEMBER_SHA256
            data = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1)
            np.testing.assert_allclose(data[:,0], np.radians(np.arange(24)*15), atol=1e-13, rtol=0)
            np.testing.assert_allclose(data[:,1], AMPLITUDES, atol=5.01e-7, rtol=0)
            print("3131 original signed amplitude table OK")
        raise SystemExit(0)
    if args.list_source:
        with fetch_source() as arc:
            for member in arc.infolist():
                print(member.filename, member.file_size)
        raise SystemExit(0)
    result = tidy({"group":group_and_polarization(), "graphene":graphene(), "hBN":heterodyne()})
    path = HERE / "independent_results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3131 independent output mismatch")
        print("3131 independent OK")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
