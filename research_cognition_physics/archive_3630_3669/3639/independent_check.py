import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

def observables(sites, gaps, times):
    # Columns are the exact eigenvectors, rows the physical sites.
    h = (sites * gaps) @ sites.conj().T
    state = sites[:,0]
    a, b = 0, 1
    ma = sites[a,1:].conj()*state[a]
    mb = sites[b,1:].conj()*state[b]
    weight = ma.conj()*mb
    freq = np.array(gaps[1:])
    current = 2*(state[a].conj()*h[a,b]*state[b]).imag
    np.testing.assert_allclose(weight.imag.sum(),0.,atol=1e-12)
    np.testing.assert_allclose(2*(freq @ weight.imag),current,atol=1e-12)
    signed = 2*np.sum(weight.imag/freq**2)
    k = [4*np.sum(weight.imag*np.sin(freq*t)/freq) for t in times]
    tangent = np.column_stack((ma/freq,mb/freq))
    real_metric = (tangent.conj().T @ tangent).real
    side_norm = (abs(ma[-1])**2+abs(mb[-1])**2)/2
    return current,signed,np.array(k),real_metric,side_norm


def compute(cfg):
    # A Fourier trimer is a physical three-site triangle with uniform populations.
    levels = cfg["energies"]
    d1,d2 = levels[1:]
    f = np.exp(2j*np.pi*np.outer(np.arange(3),np.arange(3))/3)/np.sqrt(3)
    baseline = np.eye(4,dtype=complex)
    baseline[:3,:3] = f
    trial = []
    for high in cfg["high_gaps"]:
        gaps = np.r_[levels,high]
        first = observables(baseline,gaps,cfg["windows"])
        second_sites = baseline.conj().copy()
        share = 2*(d2-d1)/(high-d1)
        assert 0<share<1
        sub = np.array([[np.sqrt(1-share),np.sqrt(share)],
                        [-np.sqrt(share),np.sqrt(1-share)]])
        second_sites[:,[1,3]] = second_sites[:,[1,3]] @ sub
        np.testing.assert_allclose(second_sites.conj().T@second_sites,np.eye(4),atol=1e-13)
        altered = observables(second_sites,gaps,cfg["windows"])
        np.testing.assert_allclose(first[0],altered[0],atol=1e-12)
        trial.append(dict(high_gap=high, above_band_probability_strength=altered[4],
                          energy_weighted_above_band_strength=high*altered[4],
                          equal_link_current=altered[0],
                          first_curvature=first[1], second_curvature=altered[1],
                          first_windows=first[2].tolist(), second_windows=altered[2].tolist(),
                          difference_of_real_metrics=np.linalg.norm(first[3]-altered[3],2)))
    return {"four_site_samples":trial}

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute({"energies":[0,1.3,3.4],"high_gaps":[12,80,600,5000],"windows":[0.75,1.7,2.6]})
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
