"""Spin-blind sixth moment, finite Ramsey witness and flat spin-link reversal."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1, -1])


def apparatus(reflected=False, twist=False):
    primary = json.loads((HERE/"inputs.json").read_bytes())
    ring = json.loads((HERE/primary["ring"]).read_bytes())
    old = json.loads((HERE/primary["source"]).read_bytes())
    refs = json.loads((HERE/primary["references"]).read_bytes())["calibrated_neutral_reference_bloch_vectors"]
    sites = []
    for label, lo, hi in zip("ABC", ring["site_costs"],primary["orthogonal_line_site_energies"]):
        x,y,z = refs[label]
        axis = x*X + (-1 if reflected else 1)*y*Y + z*Z
        sites.append(lo*(I+axis)/2 + hi*(I-axis)/2)
    assert ring["forward_edge_phases"] == [0,0,0]
    bound = math.isqrt(old["reserve_energy_per_link"]//old["electric_energy_unit"])
    nodes = [(n,j) for n in range(-bound,bound+1) for j in range(3) if n<bound or j==0]
    dirs = [I,I,1j*X if twist else I]
    links=[dirs[(i+1)%3]@dirs[i].conj().T for i in range(3)]
    assert np.allclose(links[2]@links[1]@links[0], I)
    size=2*len(nodes)
    h=np.zeros((size,size),complex)
    spectra=[]
    for i,(n,j) in enumerate(nodes):
        row=slice(2*i,2*i+2)
        h[row,row]=sites[j]
        child=(n+int(j==2),(j+1)%3)
        if child in nodes:
            k=nodes.index(child)
            col=slice(2*k,2*k+2)
            hop=ring["forward_edge_strengths"][j]*links[j]
            h[col,row]=hop
            h[row,col]=hop.conj().T
            if n==0:
                dimer=np.block([[sites[j],hop.conj().T],[hop,sites[(j+1)%3]]])
                spectra.append(np.linalg.eigvalsh(dimer))
    # Calibrated resonant switches for two transfers, stationary B site holds for pi/8.
    v,u=np.linalg.eigh(sites[1])
    spin=links[1]@(u@np.diag(np.exp(-1j*v*math.pi/8))@u.conj().T)@links[0]@np.array([1,0])
    v,u=np.linalg.eigh(sites[2])
    p_low=abs(np.vdot(u[:,0],spin))**2
    return h, 2*nodes.index((0,0)), 2*nodes.index((1,0)), spectra,p_low


def delta_moments(h, start, end, max_degree):
    # Each H entry has denominator 20. Two integer recursions give exact
    # imaginary parts of the open-loop blocks, one for each incident spin.
    integer=h*20
    assert np.max(np.abs(integer-np.rint(integer.real)-1j*np.rint(integer.imag)))<1e-14
    edges=[[(j,round(integer[i,j].real),round(integer[i,j].imag)) for j in np.flatnonzero(h[i])] for i in range(len(h))]
    moments=[]
    for spin in range(2):
        re=[int(i==start+spin) for i in range(len(h))]
        im=[0]*len(h)
        col=[]
        for k in range(max_degree+1):
            col.append(F(im[end+spin],20**k))
            newre=[sum(a*re[j]-b*im[j] for j,a,b in row) for row in edges]
            newim=[sum(a*im[j]+b*re[j] for j,a,b in row) for row in edges]
            re,im=newre,newim
        moments.append(col)
    return moments[0],[(a+b)/2 for a,b in zip(*moments)]


def finite(half_differences, time, bound):
    # Delta P_X and Delta P_Y = half the full return-function difference.
    kmax=len(half_differences)-1
    poly=[F(0),F(0)]
    coeff=F(1)
    for k,val in enumerate(half_differences):
        poly[k%2]+= ((1,-1,-1,1)[k%4])*coeff*val
        coeff*=F(time,k+1)
    tail=(bound*time)**(kmax+1)/math.factorial(kmax+1)
    per_route_tail=float(tail)
    assert per_route_tail<1e-20
    return {"Delta_P_real_quadrature":round(float(poly[0]),12),
            "Delta_P_imag_quadrature":round(float(poly[1]),12),
            "truncation_abs_up": float(f"{1.001*per_route_tail:.4g}")}


def run():
    h,i,j,sp,p=apparatus()
    h_m,i_m,j_m,_,_=apparatus(reflected=True)
    h_t,i_t,j_t,sp_t,p_t=apparatus(twist=True)
    for a,b in zip(sp,sp_t):
        assert np.max(abs(a-b))<1e-12
    bound=F(251,20)
    assert np.max(np.abs(h).sum(axis=1))<=float(bound)+1e-14
    anchor,mix=delta_moments(h,i,j,170)
    for other,ii,jj in [(h_m,i_m,j_m),(h_t,i_t,j_t)]:
        cert,unpol=delta_moments(other,ii,jj,12)
        assert all(a==-b for a,b in zip(cert,anchor))
        assert all(a==-b for a,b in zip(unpol,mix))
    assert not any(anchor[:5]) and not any(mix[:6])
    assert anchor[5]==-F(54,25) and mix[6]==-2*anchor[5]
    finite_values={f"t{time}":finite(mix,time,bound) for time in (1,3)}
    return {"round":1922, "full_dimension":len(h), "m5_im_anchor":float(anchor[5]),
            "m5_im_mixed":float(mix[5]),"m6_im_mixed":float(mix[6]),
            "full_spin_unread":finite_values,
            "same_spectra_for_all_three_dimers":True,
            "open_route_C_low_probability_scalar_and_twisted":[round(float(p),12),round(float(p_t),12)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=parser.parse_args()
    wire=(json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    output=HERE/"independent_results.json"
    if cfg.check:
        if wire!=output.read_bytes():
            raise SystemExit("comparison failed")
    else:
        output.write_bytes(wire)
    print(hashlib.sha256(wire).hexdigest()[:12])
