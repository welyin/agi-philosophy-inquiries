"""Independent null-sheet propagation, real-space current variance and large-area bound."""
import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def variance_multiplier():
    # Integrate the interior divided difference squared on [0,1]^2.
    coeff = [0,1,-3,2]
    divided = [(i-1-j,j,c) for i,c in enumerate(coeff) for j in range(i)]
    inside = sum(F(c*d,(a+i+1)*(b+j+1)) for a,b,c in divided for i,j,d in divided)
    # The two exterior components are equal by reflection, with the factor 2 for order.
    outside = 4*sum(F(c*d,i+j) for i,c in enumerate(coeff) for j,d in enumerate(coeff) if i*j)
    return (inside+outside)/8  # variance times pi


def propagate(a, area, grid):
    x = np.linspace(0.,1.,grid+1)
    u = x-2
    dx = 1/grid
    z = x[1:-1]*(1-x[1:-1])
    f = np.zeros_like(x)
    fp = np.zeros_like(x)
    f[1:-1] = np.exp(1-.25/z)
    fp[1:-1] = f[1:-1]*(1-2*x[1:-1])/(4*z*z)
    q = (a*fp)**2/36000.
    r = np.ones_like(x)
    for i in range(grid-1,0,-1):
        r[i-1] = 2*r[i]-r[i+1]-dx*dx*r[i]*q[i]
    deriv = np.gradient(r,dx,edge_order=2)
    inv_r2 = r**-2
    eta = -np.ones_like(x)
    eta[:-1] -= np.cumsum((dx/2*(inv_r2[:-1]+inv_r2[1:]))[::-1])[::-1]
    def integral(y):
        return dx*(sum(y)-.5*(y[0]+y[-1]))
    b = [integral((h-u)*r**2*fp**2)*area*a*a for h in (0.,1.,.5)]
    m = [integral((h-eta)*r**2*(r*fp+deriv*f)**2)*area*a*a for h in (0.,1.,.5)]
    y = np.clip(eta+2.,0.,1.)
    probe = y*(1-y)*(1-2*y)
    mean = a*math.sqrt(area)*integral(probe*(r*fp+deriv*f))
    variance = float(variance_multiplier())/math.pi
    correct = (1+math.erf(abs(mean)/math.sqrt(2*variance)))/2
    k = math.tau*m[0]
    return {"B":b,"K":(math.tau*np.array(m)).tolist(),"sign_success":correct,
            "even_residual_lower_from_bit":max(0.,k-math.log(2))}


def evaluate():
    assert variance_multiplier() == F(1,48)
    out = {}
    earlier = json.loads((HERE/"../../archive_2787_2802/2802/results.json").read_text(encoding="utf8"))
    for key,a,area in [("old",1.,1.),("fixed",.125,1.),("large1",.25,1.),("large2",.125,4.)]:
        row = propagate(a,area,2048)
        second = propagate(a,area,4096)
        for field in row:
            np.testing.assert_allclose(row[field],second[field],rtol=8e-7,atol=1e-9)
        if key=="old":
            data = np.array(earlier["three_endpoint_readings"])
            np.testing.assert_allclose(second["B"],data[:,0],rtol=1e-8)
            np.testing.assert_allclose(second["K"],math.tau*data[:,2],rtol=1e-8)
        out[key]=second
    assert min(out[k]["even_residual_lower_from_bit"] for k in ["large1","large2"])>2.87
    return {"vacuum_variance":1/(48*math.pi),"cases":out}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=evaluate()
    if parser.parse_args().check:
        expected=json.loads((HERE/"independent_results.json").read_text(encoding="utf8"))
        assert result.keys()==expected.keys() and result["cases"].keys()==expected["cases"].keys()
        for k,row in result["cases"].items():
            for field,v in row.items():
                np.testing.assert_allclose(v,expected["cases"][k][field],rtol=1e-8,atol=1e-11)
        np.testing.assert_allclose(result["vacuum_variance"],expected["vacuum_variance"],rtol=1e-13)
        print("2906 independent current variance, finite-area windows and old pulse matched")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
