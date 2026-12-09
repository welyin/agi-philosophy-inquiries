"""Hole-array measurements from Dataverse V3, with optional original-workbook and route checks."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
BOOKS = {
    5205449: "48ae2d379e481d369cade2a30593edc97d8a1c01bb2e714b49c371a860e6fc9e",
    5205450: "40b182a0215304a9d01731d9c69e529316c067a051bfd4d465bb052aba538e27",
}
ROUTES = [5212165, 5212193, 5212175, 5212273, 5212209, 5212155, 5212221]
LOGICAL_Z = [-0.003643288896249068, 0.001622196117916876]
LOGICAL_X = [0.01573504385390758, 0.008833806650874874]
Z_GRID = [3.515942028985507, 4.168115942028986]
X_GRID = [3.514285714285715, 4.014285714285714]
CORRELATIONS = [[0.0954155281388866, 0.02746267008915017, 0.007314178465954569, 0.001462835693190913],
                [0.1046875874028081, 0.03809363987246182, 0.01015271018627286, 0.004055490294792192]]


def read_sheet(path, sheet):
    with zipfile.ZipFile(path) as book:
        root = ET.fromstring(book.read(f"xl/worksheets/sheet{sheet}.xml"))
    return [[float("".join(cell.itertext())) for cell in row] for row in root.iter()
            if row.tag.endswith("}row")][1:]


def check_originals(folder):
    files = {i: folder / f"socadat3240-{i}.dat" for i in BOOKS}
    for i, path in files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == BOOKS[i]
    for expected, identifier, sheet, col in [(LOGICAL_Z, 5205449, 1, 1), (LOGICAL_X, 5205449, 2, 1),
                                             (CORRELATIONS, 5205450, 1, slice(1, None))]:
        rows = read_sheet(files[identifier], sheet)
        actual = {row[0]: row[col] for row in rows}
        grid = X_GRID if expected is LOGICAL_X else Z_GRID
        for x, value in zip(grid, expected):
            idx = min(actual, key=lambda xx: abs(xx-x))
            assert abs(idx-x) < 1e-12
            np.testing.assert_allclose(actual[idx], value, rtol=1e-14, atol=0)
    for i in ROUTES:
        with np.load(folder / f"socadat3240-{i}.dat", allow_pickle=False) as table:
            routes = table[table.files[0]]
            assert routes.shape == (6, 12)
            assert all(len(set(row)) == 12 for row in routes)


def results():
    length, error = 12, 0.01
    data = []
    for detuning, single, row in zip(Z_GRID, LOGICAL_Z, CORRELATIONS):
        c = np.array(row)
        data.append(dict(detuning=detuning, ZL=single, absolute_pair_product=row,
                         best_observed_agreement=((1+c)/2).tolist(),
                         max_agreement_under_correlated_read_errors=((1+np.minimum(1, c+2*length*error))/2).tolist(),
                         independent_symmetric_flip_agreement=((1+c/(1-2*error)**length)/2).tolist()))
    # Two complementary tests on a common logical input and output. Loss scores zero.
    eye = np.eye(4)
    x = np.array([[0,1],[1,0]]); z = np.diag([1,-1])
    px = (eye + np.kron(x, x))/2
    pz = (eye + np.kron(z, z))/2
    bell = np.array([1,0,0,1])/np.sqrt(2)
    np.testing.assert_allclose(px@pz, np.outer(bell,bell))
    assert min(np.linalg.eigvalsh(eye-px-pz+px@pz)) >= -1e-12
    example = np.diag([1,0,0,1])/2
    classical_pair = [np.trace(test @ example) for test in (px,pz)]
    assert abs(sum(classical_pair)-1.5) < 1e-14
    return dict(pair_data=data, X_settings_with_independent_preparations=list(zip(X_GRID, LOGICAL_X)),
                absolute_parity_error_union_bound=2*length*error,
                iid_parity_readout_attenuation=(1-2*error)**length,
                classical_channel_score_saturating_bound=classical_pair,
                constant_preparation_channel_Bell_fidelity=0.25)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--originals", type=Path)
    cmd = p.parse_args()
    if cmd.originals:
        check_originals(cmd.originals)
    frozen = HERE / "independent_results.json"
    data = json.loads(json.dumps(results()))
    if cmd.check:
        assert json.loads(frozen.read_text(encoding="utf-8")) == data
        print("3240 independent: OK")
    else:
        frozen.write_text(json.dumps(data,indent=2)+"\n", encoding="utf-8")
