"""Partner return and kinetic energy of an actual translated-oscillator threshold."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
COUNTS = np.arange(9)
THRESHOLDS = np.arange(8) + .5


def cdf(value):
    return math.erfc(-value/math.sqrt(2))/2


def sharp():
    hit = np.array([[cdf(k-t) for k in COUNTS] for t in THRESHOLDS])
    overlap = np.array([1-np.abs(col[:,None]-col[None,:]) for col in hit])
    return hit, overlap


def angle_readout(halfwidth,order):
    """Lengths in initial oscillator rms widths. A full measurement has two outcomes."""
    nodes, weights = leggauss(order)
    hit, overlap, kinetic = [], [], []
    for t in THRESHOLDS:
        partitions = sorted(set([*range(-14,15),*(t-COUNTS-halfwidth),*(t-COUNTS+halfwidth)]))
        x_nodes, p_nodes = [], []
        for left,right in zip(partitions,partitions[1:]):
            x = (left+right)/2 + (right-left)*nodes/2
            measure = (right-left)*weights*np.exp(-x*x/2)/(2*math.sqrt(2*math.pi))
            x_nodes.extend(x)
            p_nodes.extend(measure)
        # Both tails have constant amplitudes for all eight settings and nine counts.
        x = np.array([-15.,*x_nodes,15.])
        measure = np.array([cdf(-14.),*p_nodes,cdf(-14.)])
        np.testing.assert_allclose(sum(measure),1.,atol=5e-14,rtol=0)
        distance = x[:,None]+COUNTS[None,:]-t
        theta = math.pi*np.clip((distance+halfwidth)/(2*halfwidth),0.,1.)/2
        sine, cosine = np.sin(theta), np.cos(theta)
        hit.append(measure @ (sine**2))
        gram = cosine.T@(measure[:,None]*cosine) + sine.T@(measure[:,None]*sine)
        np.testing.assert_allclose(np.diag(gram),np.ones(9),atol=5e-14,rtol=0)
        overlap.append(gram)
        band = np.array([cdf(t-k+halfwidth)-cdf(t-k-halfwidth) for k in COUNTS])
        kinetic.append((math.pi/(4*halfwidth))**2*band)
    return np.array(hit),np.array(overlap),np.array(kinetic)


def assay(hit,gram,kinetic):
    coefficients = np.linalg.solve(np.diff(hit).T,np.ones(8))
    scale = 1/np.sum(abs(coefficients))
    chances = scale*abs(coefficients)
    report = np.where(coefficients[:,None]<0,1-hit,hit)
    f = chances@report
    np.testing.assert_allclose(f,f[0]+scale*COUNTS,atol=4e-14,rtol=0)
    np.testing.assert_allclose(f+f[::-1],1,atol=4e-14)
    rows = []
    for w in (1/4,1/3):
        p = np.array([math.comb(8,int(k))*w**k*(1-w)**(8-k) for k in COUNTS])
        abstract = (p@np.sqrt(f))**2+(p@np.sqrt(1-f))**2
        irretrievable_j = chances @ ((np.sqrt(report)@p)**2+(np.sqrt(1-report)@p)**2)
        actual = np.einsum("j,k,jkl,l",chances,p,gram,p)
        assert abstract >= irretrievable_j-1e-12 and irretrievable_j >= actual-1e-12
        heat = None if kinetic is None else round(float(chances@kinetic@p),10)
        rows.append({"w":round(w,10),"ideal_binary_max":round(abstract,10),
                     "configuration_already_copied_upper":round(irretrievable_j,10),
                     "mechanical_read_undo_isolation_optimal_return":round(actual,10),
                     "mean_extra_kinetic_in_units_hbar2_over_2Mlambda2":heat})
    return {"weights":np.round(chances,10).tolist(),
            "reversed_report_indices_one_based":(np.flatnonzero(coefficients<0)+1).tolist(),
            "binary_intercept":round(f[0],10),"binary_slope":round(scale,10),"rows":rows}


def calculate():
    hit, gram = sharp()
    data={"round":2491,"lambda_over_sigma":1.,"hard":assay(hit,gram,None),
          "hard_kinetic_energy":"diverges for the specified instantaneous mechanical projectors"}
    for halfwidth in (.1,.05):
        coarse = angle_readout(halfwidth,12)
        fine = angle_readout(halfwidth,24)
        for a,b in zip(coarse,fine):
            np.testing.assert_allclose(a,b,atol=2e-11,rtol=0)
        data[str(halfwidth)] = assay(*fine)
    return data


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=json.dumps(calculate(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        assert target.read_text(encoding="utf-8")==out
    else:
        target.write_text(out,encoding="utf-8")
    print("2491 independent",hashlib.sha256(out.encode()).hexdigest()[:12])
