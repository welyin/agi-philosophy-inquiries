"""Sharp Stieltjes-moment bounds from two atomic 2P-2S kernels."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def two_atoms(a, b, xa, xb):
    # a,b in units of sqrt(s0), positive gapped measure, a < b.
    endpoint = ((1+a)/(1+b))**4
    ratio = xb/xa
    assert endpoint <= ratio <= 1
    y = ratio**0.25
    one_atom = (1-y)/(b*y-a)
    weight_at_threshold = (1-ratio)/(1-endpoint)
    lower = xa*(1+a*one_atom)**4
    upper = xa*(1+weight_at_threshold*((1+a)**4-1))
    # Rebuild both readings using each extremal spectrum.
    for positions,probabilities,total in [([one_atom],[1.],lower),
            ([0.,1.],[1-weight_at_threshold,weight_at_threshold],upper)]:
        # Probabilities refer to the measure weighted by the first atomic kernel.
        masses = [xa*p*(1+a*u)**4 for u,p in zip(positions,probabilities)]
        assert math.isclose(sum(masses),total,rel_tol=1e-12)
        for momentum,reading in [(a,xa),(b,xb)]:
            assert math.isclose(sum(m/(1+momentum*u)**4 for m,u in zip(masses,positions)),
                                reading,rel_tol=1e-12)
    return lower,upper,one_atom,weight_at_threshold


def run():
    alpha = 7.2973525643e-3
    m_e, muon, proton, deuteron = 0.51099895, 105.6583755, 938.2720894, 1875.612945
    x,w = np.polynomial.legendre.leggauss(64)
    theta = (x+1)*np.pi/4
    u,v = np.sin(theta),np.cos(theta)
    weights = w*np.pi/4 * u * (5/4)*v*v*(3-v*v)
    assert abs(sum(weights)-1)<1e-13
    def ratio(m1,m2):
        return alpha*m1*m2/(m1+m2)/(2*m_e)
    def read(a):
        return float(sum(weights/(1+a*u)**4))
    a,b = ratio(muon,proton),ratio(muon,deuteron)
    xa,xb = read(a),read(b)
    lower,upper,one_atom,thresh = two_atoms(a,b,xa,xb)
    # Independent conservative propagation for readings with relative error eta.
    eta=0.001
    interval_low = two_atoms(a,b,xa*(1-eta),xb*(1+eta))[0]
    interval_high = two_atoms(a,b,xa*(1+eta),xb*(1-eta))[1]
    electronic = ratio(m_e,proton)
    return {"muH_D_momenta_over_2me":[round(a,10),round(b,10)],
            "nominal_dirac_atomic_signals_over_B":[round(xa,10),round(xb,10)],
            "muH_single_read_B_bounds_normalized":[round(xa,8),round(xa*(1+a)**4,8)],
            "two_reads_B_bounds_normalized":[round(lower,8),round(upper,8)],
            "extremizing_single_support_u":round(one_atom,8),
            "extremizing_weight_at_threshold_in_reweighted_measure":round(thresh,8),
            "two_reads_with_independent_0p1pct_error_bounds_normalized":
                [round(interval_low,8),round(interval_high,8)],
            "ordinary_H_one_read_max_width_relative_to_lower":round((1+electronic)**4-1,8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    out = run()
    if parser.parse_args().check:
        assert out == json.loads((HERE/"independent_results.json").read_bytes())
        print("3183 two atomic-kernel endpoints and stability checked")
    else:
        print(json.dumps(out,indent=2))
