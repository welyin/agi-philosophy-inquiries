"""Full-line multi-channel scattering: finite-band return and a high-speed failure bound."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def scatter(k, slabs):
    """Units hbar=2m=1. All thresholds are equal; phases use full-line plane waves."""
    channels = len(slabs[0][1])
    unit = np.eye(channels)
    wave = np.block([[unit,unit],[1j*k*unit,-1j*k*unit]])
    transfer = np.eye(2*channels,dtype=complex)
    length = 0
    for width,potential in slabs:
        vals, vec = np.linalg.eigh(potential)
        q = np.sqrt((k*k-vals).astype(complex))
        def project(diag):
            return (vec*diag)@vec.conj().T
        c = project(np.cos(q*width))
        s = project(width*np.sinc(q*width/np.pi))
        d = project(-q*np.sin(q*width))
        transfer = np.block([[c,s],[d,c]])@transfer
        length += width
    coeff = np.linalg.solve(wave,transfer@wave)
    r = -np.linalg.solve(coeff[channels:,channels:],coeff[channels:,:channels])
    t = np.exp(-1j*k*length)*(coeff[:channels,:channels]+coeff[:channels,channels:]@r)
    assert np.max(abs(t.conj().T@t+r.conj().T@r-unit)) < 5e-11
    return t,r


def run():
    n = 2
    g = ((n+1)**2-n*n)*np.pi**2/2
    resonance = np.pi*np.sqrt(((n+1)**2+n*n)/2)
    x = np.array([[0,1,0],[1,0,0],[0,0,0]],complex)
    z = np.diag([1,-1,0]).astype(complex)
    slabs = [(1.,g*x)]
    resonant, reflected = scatter(resonance,slabs)
    assert abs(abs(resonant[1,0])**2-1) < 1e-12
    assert np.max(abs(reflected)) < 1e-12
    cases = {}
    for name,model in [("resonant_rectangle",slabs),("two_noncommuting_slabs",[(.6,g*x),(.4,g*z)])]:
        norm_area = sum(width*np.linalg.norm(v,2) for width,v in model)
        cutoff = 5*norm_area  # q(k) <= 0.1 for the entire high-momentum window
        values = []
        for k in np.linspace(cutoff,1.1*cutoff,101):
            t,r=scatter(k,model)
            q=norm_area/(2*k)
            assert np.linalg.norm(t-np.eye(3),2) <= q/(1-q)+1e-11
            values.append(abs(t[0,0])**2)
        cases[name]={"tail_return_transmitted_min_sampled":float(f"{min(values):.9g}"),
                     "tail_return_transmitted_mean_sampled":float(f"{np.mean(values):.9g}")}
    return {"single_pass_resonance_index":n,"closed_form_low_line_conversion":1,
            "certified_high_window_lower_if_mass_one_percent":"64/8100",
            "units":"hbar=2m=1","shape_checks":cases}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=run()
    raw=json.dumps(data,indent=2)+"\n"
    if parser.parse_args().check:
        assert json.loads((HERE/"independent_results.json").read_text(encoding="utf8")) == data
        print("2519 independent "+hashlib.sha256(raw.encode()).hexdigest()[:12])
    else:
        (HERE/"independent_results.json").write_text(raw,encoding="utf8")
