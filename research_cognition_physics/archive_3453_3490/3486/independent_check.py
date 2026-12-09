"""Read the even and odd momentum sidebands of two crossing clock gradients on a real parity lattice."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    base = json.loads((HERE / cfg["calibrated_band"]).read_bytes())[-1]["root"]
    angle = base["angle"]
    n = 32
    q = 2*np.pi/n
    x,y = np.indices((n,n))
    z = np.diag([1.,-1.])
    sx = np.array([[0.,1.],[1.,0.]])
    sy = np.array([[0.,-1j],[1j,0.]])
    beta = np.kron(sx,sx)
    spin = np.kron(sy,z)
    carriers = np.stack([(-1.)**(i*x+j*y) for i in range(2) for j in range(2)],axis=-1)/n
    shape = 2*(np.cos(angle)*np.sin(q)-np.sin(angle)*np.sin(3*q))
    rows = []
    for mass in base["masses"]:
        for gain in (1.,.7,-.7):
            def h(v):
                terms = []
                for axis in (0,1):
                    first = np.roll(v,-1,axis=axis)-np.roll(v,1,axis=axis)
                    third = np.roll(v,-3,axis=axis)-np.roll(v,3,axis=axis)
                    terms.append(-1j*(np.cos(angle)*first-np.sin(angle)*third))
                return terms[0]+gain*(-1.)**x*terms[1]+mass*(-1.)**(x+y)*v
            def local(v, axis):
                profile = np.sin(q*(x if axis==0 else y))/q
                return (profile*h(v)+h(profile*v))/2
            for sign in (1,-1):
                chi=(np.eye(4)+sign*spin)@(np.eye(4)+beta)@np.array([1.,0,0,0])
                chi /= np.linalg.norm(chi)
                initial = carriers@chi
                assert np.linalg.norm(h(initial)-mass*initial)<1e-12
                expected_even=sign*gain*shape**2/(4*q*q)
                expected_odd=(1-gain**2)*shape**2/(4*q*q)
                ref_even=2*np.cos(q*x)*np.cos(q*y)*initial
                ref_odd=-2*np.sin(q*x)*np.sin(q*y)*initial
                assert abs(np.linalg.norm(ref_even)-1)+abs(np.linalg.norm(ref_odd)-1)<1e-12
                out=1j*(local(local(initial,1),0)-local(local(initial,0),1))
                even,odd=np.vdot(ref_even,out),np.vdot(ref_odd,out)
                assert abs(even-expected_even)+abs(odd-1j*expected_odd)<1e-12
                assert np.linalg.norm(out-even*ref_even-odd*ref_odd)<2e-12
                rows.append(dict(mass=mass, y_gain=gain, spin=sign,
                                 even_real=float(even.real), odd_imaginary=float(odd.imag)))
    return dict(length=n, q=q, rows=rows)


def approx(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(approx(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(approx(x,y) for x,y in zip(a,b))
    return np.isclose(a,b,rtol=1e-9,atol=2e-11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert approx(result,json.loads(path.read_bytes()))
    else:
        with path.open("x",encoding="utf8") as dest:
            dest.write(json.dumps(result,indent=2)+"\n")
    print("cross-axis spin orientation and shear sideband checked on the real lattice")
