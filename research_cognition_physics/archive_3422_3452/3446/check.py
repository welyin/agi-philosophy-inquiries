"""Transverse pair flow and axial mechanical work in the same hopping material."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


class Sea:
    def __init__(self, size, material):
        k = np.pi*((np.arange(size)+.5)/size-.5)
        c, s = math.cos(material["angle"]), math.sin(material["angle"])
        f = 2*(c*np.sin(k)-s*np.sin(3*k))
        vel = 2*(c*np.cos(k)-3*s*np.cos(3*k))
        self.vx2 = (vel**2)[:,None,None]
        self.z2 = (f**2)[None,None,:]
        self.xy = (f**2)[:,None,None]+(f**2)[None,:,None]
        self.mass = material["masses"]

    def bands(self, stretch, chi):
        lam = math.exp(-chi*(stretch-1))
        return [m*m + self.xy + lam*lam*self.z2 for m in self.mass]

    def susceptibility(self,stretch,chi):
        return sum(np.mean(w**-.5) for w in self.bands(stretch,chi))

    def stiffness(self, stretch, chi, g):
        w = self.bands(stretch,chi)
        def diff(x):
            return sum(np.mean(1/np.sqrt(b+x)) for b in w)-1/g
        if diff(0.) <= 0:
            return 0.,0.
        lo, hi = 0.,(4*g)**2
        for _ in range(45):
            x = (lo+hi)/2
            if diff(x)>0:
                lo=x
            else:
                hi=x
        x = (lo+hi)/2
        j = sum(np.mean(self.vx2*(b+x)**-1.5) for b in w)
        return x,x*j/2

    def log_derivative(self, chi, g):
        x,rho = self.stiffness(1,chi,g)
        w = [b+x for b in self.bands(1,chi)]
        j = 2*rho/x
        x_prime = 2*chi*sum(np.mean(self.z2*b**-1.5) for b in w)/sum(np.mean(b**-1.5) for b in w)
        j_prime = -1.5*sum(np.mean(self.vx2*(x_prime-2*chi*self.z2)*b**-2.5) for b in w)
        return x,rho,x_prime/x+j_prime/j

    def critical_stretch(self,chi,g):
        lo,hi=.5,1.
        assert self.susceptibility(lo,chi)<1/g<self.susceptibility(hi,chi)
        for _ in range(42):
            mid=(lo+hi)/2
            if self.susceptibility(mid,chi)<1/g:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2


def run(config):
    original=json.loads((BASE/config["material"]).read_text(encoding="utf8"))[-1]["root"]
    chi=config["slope_chi"]
    tables=[]
    for n in config["grids"]:
        sea=Sea(n,original)
        gc=1/sea.susceptibility(1,chi)
        coefficient=gc*sum(np.mean(sea.z2*b**-1.5) for b in sea.bands(1,chi))
        rows=[]
        for delta in config["detunings"]:
            g=gc*(1+delta)
            x,rho,ratio=sea.log_derivative(chi,g)
            h=delta*2e-3
            rho_plus=sea.stiffness(1+h,chi,g)[1]
            rho_minus=sea.stiffness(1-h,chi,g)[1]
            secant=(rho_plus-rho_minus)/(2*h*rho)
            assert abs(ratio-secant)<1e-4
            rows.append(dict(detuning=delta, gap_squared=x, rho_transverse=rho,
                             tension_over_energy_density=ratio, finite_stroke_ratio=secant,
                             force_amplitude_per_cell_per_q_squared=rho*ratio/2,
                             compression_where_flow_vanishes=1-sea.critical_stretch(chi,g)))
        tables.append(dict(mesh=n,gc=gc,residue_per_chi=coefficient,rows=rows))
    u,v=tables[-2:]
    for r,s in zip(u["rows"],v["rows"],strict=True):
        assert all(abs(r[k]-s[k])<5e-5*(1+abs(s[k])) for k in s)
    assert abs(v["rows"][0]["detuning"]*v["rows"][0]["tension_over_energy_density"]/chi-v["residue_per_chi"])<.002
    return dict(ensemble="fixed layer count, pitch derivative at 1, transverse phase twist, per replica",
                grids=tables)


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-7)
    return a==b


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    data=run(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    out=BASE/"results.json"
    if check:
        assert matches(data,json.loads(out.read_text(encoding="utf8")))
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data["grids"][-1]))
