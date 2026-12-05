"""Exact binary readout on a band of shifts, its sharp momentum cost, and hidden timing information."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

NODES, WEIGHTS = np.polynomial.legendre.leggauss(96)


def integrate(f, lo, hi):
    if hi <= lo:
        return 0.
    x=(hi+lo)/2+(hi-lo)*NODES/2
    return float((hi-lo)*np.dot(WEIGHTS, f(x))/2)


def overlap(shift, w):
    half=np.pi/(2*w)
    lo,hi=max(-w,shift-w),min(w,shift+w)
    return integrate(lambda x: np.cos(half*x)*np.cos(half*(x-shift))/w,lo,hi)


def analytic_overlap(shift,w):
    t=abs(shift)/(2*w)
    return 0. if t>=1 else (1-t)*np.cos(np.pi*t)+np.sin(np.pi*t)/np.pi


def run():
    time=0.5
    rlo,rhi=1.94,1.98
    w=time*rlo
    k=np.pi/(2*w)
    norm=integrate(lambda x: np.cos(k*x)**2/w,-w,w)
    var=integrate(lambda x: k*k*np.sin(k*x)**2/w,-w,w)
    assert abs(norm-1)<1e-13 and abs(np.sqrt(var)*w-np.pi/2)<1e-13
    gaps=np.linspace(rlo,rhi,11)
    cross=max(abs(overlap(time*(r+s),w)) for r in gaps for s in gaps)
    differences=np.linspace(0.,1.999*w,51)
    err=max(abs(overlap(z,w)-analytic_overlap(z,w)) for z in differences)
    # A pure Gaussian has the very same momentum variance, with a strictly positive best error.
    gaussian=np.exp(-var*(2*time*rlo)**2/2)
    error=gaussian**2/(2*(1+np.sqrt(1-gaussian**2)))
    same_sign=overlap(time*(rhi-rlo),w)
    assert cross<1e-12 and err<1e-12 and 0<same_sign<1 and 0<error<1e-4
    # For coherent source labels, different positive displacements leave different pointer states.
    # A reversible phase plate followed by untranslation returns one common packet for all eigenbranches.
    shifts=np.array([rlo,-rlo,rhi,-rhi])*time
    signs=np.sign(shifts)
    amps=np.array([0.31,0.42j,-0.57,0.48j]);amps=amps/np.linalg.norm(amps)
    uncomputed=np.outer(signs*amps,(signs*amps).conj())
    noisy=uncomputed*np.array([[overlap(u-v,w) for v in shifts] for u in shifts])
    distance=np.linalg.norm(uncomputed-noisy,ord="nuc")/2
    assert distance>0.3
    return {"round":2712,"independent":True,"r_band":[rlo,rhi],"time":time,
            "packet_support_half_width":w,"momentum_variance":round(var,12),
            "sharp_dimensionless_time_gap_momentum":round(w*np.sqrt(var),12),
            "all_opposite_sign_packet_overlaps":round(cross,12),
            "positive_packets_of_different_gaps_overlap":round(same_sign,12),
            "gaussian_same_variance_best_binary_error_at_low_gap":round(float(error),12),
            "four_coherent_branches_omitted_untranslation_trace_distance":round(float(distance),12),
            "independent_quadrature_vs_analytic_error":round(err,12)}


if __name__=="__main__":
    data=run()
    path=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert data==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2712 independent PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
