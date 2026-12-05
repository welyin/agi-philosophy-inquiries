"""Regenerate the Dy recoil/fluorescence comparisons from the authors' figure tables."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
U = SOURCE["units"]
HBAR = U["hbar_J_s"]
MASS = U["u_kg"] * U["atomic_mass_u_approx"]
K = 2 * math.pi / (U["lambda_nm"] * 1e-9)
PULSE = U["pulse_us"]
TIME = [int(row[0]) for row in SOURCE["tables"]["Fig2b"]["rows_2_to_19"]]
END = SOURCE["anchor_times_us"]


def check_workbooks(path):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE["zip_sha256"]
    ns = {"e": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for table in SOURCE["tables"].values():
            book = archive.read(table["zip_entry"])
            assert hashlib.sha256(book).hexdigest() == table["sha256"]
            with zipfile.ZipFile(io.BytesIO(book)) as files:
                strings = ["".join(item.itertext()) for item in
                           ET.fromstring(files.read("xl/sharedStrings.xml"))]
                sheet = ET.fromstring(files.read("xl/worksheets/sheet1.xml"))
                rows = []
                for row in sheet.findall(".//e:row", ns):
                    values = []
                    for cell in row.findall("e:c", ns):
                        value = cell.find("e:v", ns)
                        if value is not None:
                            values.append(strings[int(value.text)] if cell.get("t") == "s"
                                          else float(value.text))
                    if values:
                        rows.append(values)
                assert rows == [table["header"], *table["rows_2_to_19"]]


def gauss(order, lo, hi):
    v, w = np.polynomial.legendre.leggauss(order)
    return lo + (hi-lo)*(1+v)/2, (hi-lo)*w/2


def kernel(qhat, omega_khz, weight, delta=PULSE):
    # qhat = (k_in-k_out)/k; the absolute signs of y,z drop out for diagonal traps.
    omega = 2*math.pi*1000*np.asarray(omega_khz)
    q2 = K**2*np.asarray(qhat)**2
    initial = q2 @ (HBAR/(2*MASS*omega))
    rate = (q2 @ (HBAR*omega/(2*MASS))) * 1e-12  # time is in microseconds
    weight = np.asarray(weight) * np.exp(-initial)
    shifts, weights = gauss(12, 0, delta)
    return np.array([sum(w*np.sum(weight*np.exp(-rate*(t+s)**2))
                         for s, w in zip(shifts, weights))/delta for t in TIME])


def mechanical(order=36, patch=None):
    # u is the cosine from the incident horizontal x direction, psi rotates in yz.
    # The two disjoint azimuth sectors of each patch make it even in y,z.
    if patch is None:
        us, wu = gauss(order, -1, 1)
        angle, wa = gauss(2*order, -math.pi, math.pi)
    else:
        us, wu = gauss(order, patch-.13, patch+.13)
        a, b = gauss(order, -.57, .57)
        angle, wa = np.concatenate((a, a+math.pi)), np.tile(b, 2)
    u, a = np.meshgrid(us, angle, indexing="ij")
    nz = np.sqrt(1-u*u)*np.sin(a)
    ny = np.sqrt(1-u*u)*np.cos(a)
    qhat = np.stack((1-u, -ny, -nz), axis=-1).reshape(-1, 3)
    weight = np.outer(wu, wa)*(1-u)*(1+nz**2)/2
    return kernel(qhat, [24,24,39], weight.ravel())/(8*math.pi/3)


def optical(freq, uniform_pupil=False, order=36):
    if not uniform_pupil:
        return kernel([[1,0,-1]], [freq]*3, [1.0])
    u, wu = gauss(order, math.sqrt(1-U["NA_fluorescence"]**2), 1)
    angle, wa = gauss(2*order, -math.pi, math.pi)
    nz, a = np.meshgrid(u, angle, indexing="ij")
    nx, ny = np.sqrt(1-nz**2)*np.cos(a), np.sqrt(1-nz**2)*np.sin(a)
    qhat = np.stack((1-nx,-ny,-nz), axis=-1).reshape(-1,3)
    weight = np.outer(wu,wa)*(1+nz**2)/2
    return kernel(qhat, [freq]*3, weight.ravel()/weight.sum())


def holdout(values, col, curve):
    arr = np.asarray(values)
    y, se = arr[:,col], arr[:,col+1]
    a,b = [TIME.index(t) for t in END]
    out = {}
    for t in TIME:
        if t in END:
            continue
        i = TIME.index(t)
        mix = (curve[i]-curve[b])/(curve[a]-curve[b])
        pred = mix*y[a]+(1-mix)*y[b]
        terms = np.array([se[i], -mix*se[a], -(1-mix)*se[b]])
        out[str(t)] = {"pred":pred,"observed":y[i],"residual":y[i]-pred,
                       "lambda":mix,"sem_if_independent":np.linalg.norm(terms),
                       "sem_upper_any_cov":abs(terms).sum()}
    return out


def calculate():
    b,c = (SOURCE["tables"][k]["rows_2_to_19"] for k in ("Fig2b","Fig2c"))
    assert TIME == [int(row[0]) for row in c]
    mech = mechanical()
    assert max(abs(mech-mechanical(56))) < 1e-10
    comparison = {"recoil":holdout(b,1,mech)}
    widths = {}
    for f,col in [(21,1),(42,4)]:
        widths[str(f)] = 1e6/math.sqrt(K**2*HBAR*2*math.pi*f*1000/MASS)
        comparison[f"optical_{f}_central"] = holdout(c,col,optical(f))
        comparison[f"optical_{f}_uniform_pupil"] = holdout(c,col,optical(f,True))
    # Three finite patches outside the vertical objective. The two anchor constraints
    # leave a one-dimensional angular freedom with a nonzero intermediate recoil.
    center = [-.80,.10,.80]
    patches = np.stack([mechanical(patch=p) for p in center],axis=1)
    an = patches[[TIME.index(t) for t in END]]
    null = np.cross(an[0],an[1])
    null /= max(abs(null))
    changes = .90*(patches@null)
    assert max(abs(changes[[TIME.index(t) for t in END]])) < 1e-12
    assert abs(changes[TIME.index(12)]) > 1e-5
    checks = {"inputs":"same 2 and 48 us endpoint means in each individual channel",
              "all_rows":comparison,"central_tau_us":widths,
              "hidden_angular_deficit":{"patch_centres_cos_incidence":center,
                  "unit_bounded_null":null.tolist(),"delta_recoil_Yminus_minus_Yplus":{
                      str(t):v for t,v in zip(TIME,changes)},
                  "max_abs_nz":math.sin(.57),"objective_min_nz":math.sqrt(.75)},
              "max_fractional_TOF_leverage_span_within_pulse":PULSE/U["tof_us"]}
    def rounded(x):
        if isinstance(x,dict):
            return {k:rounded(v) for k,v in x.items()}
        if isinstance(x,list):
            return [rounded(v) for v in x]
        if isinstance(x,(np.floating,float)):
            return round(float(x),10) or 0.0
        return x
    return rounded(checks)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-zip",type=Path)
    args=ap.parse_args()
    if args.source_zip:
        check_workbooks(args.source_zip)
    output=(json.dumps(calculate(),indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode()
    file=HERE/"results.json"
    if args.check:
        assert file.read_bytes()==output, "stored results differ"
    else:
        file.write_bytes(output)
    print("2482 "+hashlib.sha256(output).hexdigest()[:12])
