"""Trilinear frequency conversion with an ordinary finite-occupation bosonic work mode."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def converter(nphot, rf, drive):
    h = np.zeros((nphot+1,nphot+1))
    for j in range(nphot):
        h[j,j+1] = h[j+1,j] = math.sqrt((nphot-j)*(j+1)*(rf-j))
    eig, frame = np.linalg.eigh(h)
    psi = frame @ (np.exp(-1j*drive*eig)*frame[0])
    assert np.isclose(np.vdot(psi,psi),1)
    return psi


def sample(nphot, m):
    # Optical low frequency is ten quanta, high frequency eleven. RF quantum is one.
    drive = math.pi/(4*math.sqrt(m))
    eta = 1/nphot
    gain = math.sqrt(eta*(1-eta)**(nphot-1))
    j = np.arange(nphot)
    a = gain*np.sqrt(nphot-j)*converter(nphot,m,drive)[:-1]
    b = gain*np.sqrt(j+1)*converter(nphot,m+1,drive)[1:]
    # After absorption BOTH branches leave j high photons and m-j RF quanta.
    residue = 10*(nphot-1-j)+11*j + m-j
    assert np.all(residue == 10*(nphot-1)+m)
    p, q = np.vdot(a,a).real, np.vdot(b,b).real
    cross = np.vdot(a,b)
    vis = abs(cross)/math.sqrt(p*q)
    bell = (p+q+2*abs(cross))/(2*(p+q))
    corrected = np.minimum(abs(a)**2,abs(b)**2)
    # Each number-resolved successful map is proportional to the same identity isometry.
    for i, w in enumerate(corrected):
        if w:
            decoder = np.diag([math.sqrt(w)/a[i],math.sqrt(w)/b[i]])
            assert np.linalg.norm(decoder,2) < 1+1e-12
            assert np.allclose(decoder @ np.diag([a[i],b[i]]), math.sqrt(w)*np.eye(2))
    return {"N": nphot, "m": m, "p_upper":round(p,10), "p_lower":round(q,10),
            "conditional_visibility":round(vis,10), "bell_fidelity":round(bell,10),
            "exact_recovery_all_ready_with_residual_counts":round(corrected.sum(),10)}


def run():
    rows = [sample(n,m) for n,m in [(1,1),(4,4),(4,16),(4,64),(8,8),(8,64),(8,256)]]
    assert rows[0]["conditional_visibility"] == 1 and rows[0]["p_lower"] != rows[0]["p_upper"]
    for x in rows[1:]:
        assert x["conditional_visibility"] < 1
    assert rows[-1]["conditional_visibility"] > rows[-2]["conditional_visibility"]
    return {"tap_probability": "1/N", "time_in_inverse_g": "pi/(4*sqrt(m))", "rows":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    out = json.dumps(result,indent=2)+"\n"
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf8"))==result
    else:
        target.write_text(out,encoding="utf8")
    print("1934 independent",hashlib.sha256(out.encode()).hexdigest()[:12])
