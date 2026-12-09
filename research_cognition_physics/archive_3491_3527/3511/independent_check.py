"""Full scalar determinant and the first finite-wavelength transverse poles."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_bytes())


def logdet_source(length, mu, amp, axis):
    sites = list(np.ndindex((length,) * 4))
    H = np.eye(len(sites), dtype=complex) * (mu**2 + 8)
    for idx, x in enumerate(sites):
        for d in range(4):
            nxt = list(x)
            nxt[d] = (nxt[d] + 1) % length
            end = np.ravel_multi_index(nxt, (length,)*4)
            shape = 1. if axis is None else math.cos(2*math.pi*x[axis]/length)
            phase = np.exp(1j*(amp*shape if d == 1 else 0.))
            H[idx, end] -= phase
            H[end, idx] -= phase.conjugate()
    sign, value = np.linalg.slogdet(H)
    assert abs(sign-1) < 1e-11
    return value/len(sites)


def box(mu, length):
    mom = np.arange(length)*2*np.pi/length
    k = np.meshgrid(mom, mom, mom, mom, indexing="ij")
    G = 1/(mu*mu+sum(4*np.sin(item/2)**2 for item in k))
    w = np.sin(k[1])**2
    uniform = np.mean(2*np.cos(k[1])*G-4*w*G*G)
    base = logdet_source(length, mu, 0, None)
    result = []
    for axis in (0, 3):
        differ = G-np.roll(G,1,axis=axis)
        expected = 2*np.mean(w*differ**2)
        estimates = []
        for amp in CFG["finite_source_amplitudes"]:
            mod = logdet_source(length,mu,amp,axis)
            twist = logdet_source(length,mu,amp,None)
            estimates.append((4*(mod-base)-2*(twist-base))/amp**2)
        ext = (4*estimates[1]-estimates[0])/3
        assert abs(ext-expected) < 5e-8
        result.append({"axis":axis,"numerical_two_sources":estimates,"extrapolated":ext,
                       "positive_difference":expected})
    return {"finite_uniform_holonomy":uniform,"space_and_time":result}


def resonances(n, mu):
    k = (np.arange(n)+.5)*2*np.pi/n - np.pi
    x, y, z = k[:,None,None], k[None,:,None], k[None,None,:]
    w = np.sin(y)**2
    def modes(qx, qz):
        cosh = 1 + mu**2/2 + 2*(np.sin((x+qx)/2)**2+np.sin(y/2)**2+np.sin((z+qz)/2)**2)
        return cosh,np.sqrt((cosh-1)*(cosh+1))
    c0,s0 = modes(0,0)
    static = float(np.mean(w * c0 / (4*s0**3)))
    # Frequency and spatial quadratic coefficients are equal at zero temperature and volume infinity.
    electric = float(np.mean(w*c0/(4*s0**5)))
    output=[]
    for q in CFG["finite_wavenumbers"]:
        row = []
        for qx,qz in ((q,0),(q/math.sqrt(2),q/math.sqrt(2))):
            cm,sm = modes(-qx/2,-qz/2)
            cp,sp = modes(qx/2,qz/2)
            numerator = w*(cm*sp+cp*sm)/(4*sm*sp)
            denominator = cm*cp+sm*sp
            def kernel(omega):
                return 4*(static - np.mean(numerator/(denominator-math.cosh(omega))))
            lo, hi = 0.,1.2*q
            assert kernel(lo)>0 and kernel(hi)<0 and hi<2*CFG["rest_gap"]
            for _ in range(36):
                middle = (lo+hi)/2
                if kernel(middle)>0:
                    lo=middle
                else:
                    hi=middle
            pole=(lo+hi)/2
            row.append({"omega":pole,"phase_over_soft_speed":pole/q,
                        "two_particle_safe_threshold":2*CFG["rest_gap"],
                        "static_kernel":kernel(0),"kernel_at_omega_q":kernel(q)})
        output.append({"abs_q":q, "axis":row[0],"diagonal":row[1]})
    return {"order":n,"electric_soft":electric,"modes":output}


def solve():
    gap = CFG["rest_gap"]
    mu = 2*math.sinh(gap/2)
    finite = box(mu, CFG["periodic_torus"])
    limits = [resonances(n,mu) for n in CFG["orders"]]
    for left, right in zip(limits[0]["modes"],limits[-1]["modes"]):
        for name in ("axis","diagonal"):
            assert abs(left[name]["omega"]-right[name]["omega"])<1e-6
    return {"torus":finite,"rest_gap":gap,"bare_mass":mu,"large_volume_readouts":limits}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=5e-8,rel_tol=5e-8)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=solve()
    dest=HERE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(dest.read_bytes()))
        print("3511 exact finite source determinant and real-frequency transverse poles checked")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
