"""A nodal, non-KMS mock packet for the convolution and finite-band argument."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def test():
    z0 = math.sqrt(math.pi)*(1+math.exp(-1))/2
    var = (1-math.exp(-1))**2/2
    pref = math.sqrt(math.pi/2)/(4*z0*z0)
    nodes, wts = np.polynomial.legendre.leggauss(96)

    def single(k):
        return np.cos(k)**2 * np.exp(-k*k) / z0

    def pair(k):
        return pref*np.exp(-k*k/2)*((np.cos(k)+math.exp(-.5))**2+var)

    def direct_convolution(k):
        # Center of product of the shifted Gaussians; omitted Gaussian tails outside +/-10.
        t = 10*nodes
        return float(10*np.sum(wts*single(k/2+t)*single(k/2-t)))

    probes = [-math.pi,-math.pi/2,0,math.pi/2,math.pi,4.2]
    for k in probes:
        np.testing.assert_allclose(direct_convolution(k),pair(k),rtol=5e-12,atol=1e-13)
    assert single(math.pi/2)<1e-30 and pair(math.pi/2)>0
    beta = math.log(2)/2
    rows = []
    for factor in (2/3,1.,1.5):
        rate = 2*math.pi*factor/beta
        for energy in (2.,3.2):
            limit = 2*pair(energy/rate)/rate
            # For every T>=1, multiply by interval length and bound the polynomial factor globally.
            bound = 2*pref*var*math.exp(-.5*((energy+1)/rate)**2)/rate
            scaled = []
            for duration in (4.,16.,64.):
                # Direct integration on the original two-particle spectral plane:
                # outer quadrature in the requested frequency band, inner convolution integral.
                values = [direct_convolution((energy+v/duration)/rate)/rate for v in nodes]
                scaled.append(float(np.dot(wts,values)))  # T times band mass.
            assert all(value>bound>0 for value in scaled)
            assert abs(scaled[-1]-limit)<1.e-6
            rows.append({"rate":rate,"gap":energy,"asymptotic_T_mass":float(limit),
                         "T_mass_at_4_16_64":scaled,"all_T_ge_1_lower_for_T_mass":bound})
    return {"normalizer":z0,"positive_variance_floor":var,"single_at_pi_over_2":float(single(math.pi/2)),
            "pair_at_pi_over_2":float(pair(math.pi/2)),"scaled_windows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    res=test()
    path=HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    else:
        def similar(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for key in x:
                    similar(x[key],y[key])
            elif isinstance(x,list):
                assert len(x)==len(y)
                for v,w in zip(x,y):
                    similar(v,w)
            else:
                np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-12)
        similar(res,json.loads(path.read_text(encoding="utf-8")))
    print(json.dumps(res))
