import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def gauss(n):
    pts, weights = np.polynomial.legendre.leggauss(n)
    return (1 + pts)/2, weights/2


class ThreeBody:
    def __init__(self, mass, h, cut, order):
        self.mass = mass
        self.h = h
        self.cut = cut
        self.nodes, self.weights = gauss(order)

    def spectra(self, energy):
        m, W = self.mass, energy
        v, weight = self.nodes, self.weights
        # t=(p1+p2)^2. The sin^2 change smooths both sqrt phase-space endpoints.
        dt_width = (W-3*m)*(W+m)
        t = (2*m)**2 + dt_width*np.sin(math.pi*v/2)**2
        dt = dt_width*math.pi*np.sin(math.pi*v)/2
        rel = np.sqrt(dt_width)*np.sin(math.pi*v/2)/2
        cluster = np.sqrt(t)
        pout = np.sqrt(dt_width)*np.cos(math.pi*v/2)*np.sqrt((W+m)**2-t)/(2*W)
        c = 2*v[None,:]-1
        ex = np.sqrt(1-c**2)*rel[:,None]
        ec = (W*W + t - m*m)/(2*W)
        beta, boost = pout/ec, ec/cluster
        ez1 = pout[:,None]/2 + (boost*rel)[:,None]*c
        ez2 = pout[:,None]/2 - (boost*rel)[:,None]*c
        en1 = ec[:,None]/2 + (boost*beta*rel)[:,None]*c
        en2 = ec[:,None]/2 - (boost*beta*rel)[:,None]*c
        en3 = (W*W+m*m-t)/(2*W)
        D1, D2, D3 = W*(W-2*en1), W*(W-2*en2), W*(W-2*en3[:,None])
        assert min(D1.min(), D2.min(), D3.min()) >= 3*m*m-1e-11
        xx = ex**2*(1/D1+1/D2)
        zz = ez1**2/D1 + ez2**2/D2 + pout[:,None]**2/D3
        xz = ex*(ez1/D1-ez2/D2)
        trace_sq = (xx+zz)**2
        split_sq = (xx-zz)**2+4*xz*xz
        amp_avg = trace_sq/30+split_sq/10
        # For e=(3zz-I)/sqrt(6), integrate over plane normal u=|cos(theta)|.
        u=self.cut
        below = trace_sq*(u-2*u**3+9*u**5/5)/24 + split_sq*3*(u-2*u**3/3+u**5/5)/16
        incoherent = 2*((ex**2+ez1**2)**2/D1**2+(ex**2+ez2**2)**2/D2**2+
                       pout[:,None]**4/D3**2)/15
        # dPhi3=dt/(2pi) * p/(4pi W) * p*/(4pi sqrt(t)) * dc/2.
        measure = (weight*dt*pout*rel/(32*math.pi**3*W*cluster))[:,None]*weight[None,:]
        pref=(2*self.h)**2/(2*math.pi)
        def integrate(y):
            return float(pref*np.sum(measure*y))
        return np.array([integrate(amp_avg),integrate(amp_avg-below),integrate(incoherent)])


def compute(c):
    m=c["common_particle_mass"]
    h=2*m*math.sqrt(c["lambda"])
    xs=c["euclidean_x"]
    four=c["euclidean_four_points"]
    ev,ew=gauss(c["external_energy_quadrature"])
    trial=[]
    for order in c["phase_space_quadratures"]:
        medium=ThreeBody(m,h,c["normal_abs_cos_cut"],order)
        bins=[]
        for lo,hi in c["center_energy_windows"]:
            W=lo+(hi-lo)*ev
            s=W**2
            wt=(hi-lo)*ew*2*W
            spectra=np.array([medium.spectra(energy) for energy in W])
            total,cone,incoherent=wt@spectra
            euclid=[float((wt/(s+x)**4)@spectra[:,0]) for x in xs]
            kernel=1/np.prod(s[:,None]+np.array(four)[None,:],axis=1)
            independent=np.zeros_like(s)
            for i,x in enumerate(four):
                den=math.prod(x-other for j,other in enumerate(four) if j!=i)
                independent-=1/den/(s+x)
            np.testing.assert_allclose(kernel,independent,rtol=1e-11)
            bins.append({"ds_weight":total,"cone_fraction":cone/total,"incoherent_over_coherent":incoherent/total,
                         "third_derivative_kernel":euclid,"four_point_kernel":float((wt*kernel)@spectra[:,0])})
        trial.append(bins)
    for a,b in zip(*trial):
        for key in a:
            np.testing.assert_allclose(a[key],b[key],rtol=2e-9,atol=1e-25)
    threshold = h*h/(2592*math.sqrt(3)*math.pi**3*m*m)
    excess=np.array([.02,.01,.005,.0025])*m
    ratios=[medium.spectra(3*m+eps)[0]/(threshold*eps**4) for eps in excess]
    assert abs(ratios[-1]-1)<.005
    table=[]
    for W in c["spectral_sample_energies"]:
        rate,cone,_=medium.spectra(W)
        momentum_sq=W*W/4-m*m
        two=momentum_sq**2*math.sqrt(1-4*m*m/W**2)/(30*math.pi**2)
        table.append({"W":W,"rho3":rate,"abs_normal_cos_above_cut":cone/rate,
                      "rho2_free_charged":two,"rho3_over_free_charged_pair":rate/two})
    bins=trial[-1]
    return {"cubic_h":h,"threshold_coefficient":threshold,"threshold_eps":excess.tolist(),
            "threshold_ratios":ratios,"points":table,"windows":bins,
            "calibration_held_out_area_ratio":bins[1]["ds_weight"]/bins[0]["ds_weight"],
            "four_point_both_windows":sum(x["four_point_kernel"] for x in bins),
            "derivative_both_windows":np.sum([x["third_derivative_kernel"] for x in bins],axis=0).tolist()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=1e-25), (a,b)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3312 tagged spin-two three-body cut verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
