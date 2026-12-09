"""Link photons, directional readout and the same axial two-photon matter port."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
prior = importlib.util.spec_from_file_location("original_matter", HERE.parent/"3680/check.py")
matter = importlib.util.module_from_spec(prior)
prior.loader.exec_module(matter)


def chord(q, B, d):
    return q*np.sinc(q/(2*math.sqrt(d)*B*np.pi))


def raised(w, B, d, lam):
    x = lam*(w/B)**2/d
    return w*x/(1+math.sqrt(1+x))


def frequency_matrix(qvector, B, lam):
    d = 2*np.sin(qvector/(2*B))
    skew = np.cross(d,np.eye(3)).T
    spring = skew.T@np.diag(1+lam*d*d)@skew
    modes = np.linalg.eigvalsh(spring)
    assert np.max(abs(spring@d)) < 1e-15 and abs(modes[0])<1e-15
    return B*np.sqrt(modes[1:])


def directions(B, lam, q, Q, s, m, width):
    f = chord(q,B,2)
    shift = raised(f,B,2,lam)
    face = frequency_matrix(q*np.array([1.,1.,0.])/math.sqrt(2),B,lam)
    np.testing.assert_allclose(face,[f,f+shift],rtol=2e-15)
    c = chord(Q,B,3)
    axis = chord(Q,B,1)
    body = c+raised(c,B,3,lam)
    np.testing.assert_allclose(frequency_matrix(Q*np.ones(3)/math.sqrt(3),B,lam),body,rtol=2e-15)
    def invert(gap):
        gap = max(0.,gap)
        return 2*(B/f)**2*gap*(2+gap/f)/f
    interval = [invert(shift-2*width),invert(shift+2*width)]
    predicted = [c-axis+raised(c,B,3,x) for x in interval]
    threshold = np.hypot(m,chord(Q-s,B,3))+np.hypot(m,chord(s,B,3))
    lam_cap = 3*(B/c)**2*(threshold-c)*(2+(threshold-c)/c)/c
    return dict(B_MeV=B,lam=lam,face_split_MeV=shift,lambda_fit_interval=interval,
                axis_body_split_MeV=body-axis,split_from_face_interval_MeV=predicted,
                body_minus_trial_pair_MeV=body-threshold,lambda_cap_from_trial=lam_cap)


def optical(B,w,m):
    k = 2*B*math.asin(w/(2*B))
    p = np.array([[2*B*math.asin(math.sqrt(w*w-m*m)/(2*B)),0.,0.]])
    h,_ = matter.hamiltonian(p,m,B)
    plus,minus = (matter.EYE+h[0]/w)/2,(matter.EYE-h[0]/w)/2
    vertex,contact=[],[]
    for i in [0,1]:
        t=p[0,i]/B
        alpha,eta=matter.GAMMA[i],matter.GAMMA[3+i]
        vertex.append(np.cos(t)*alpha+np.sin(t)*eta)
        contact.append((np.cos(t)*eta-np.sin(t)*alpha)/B)
    g=[]
    for sign in [1,-1]:
        hi,e2=matter.hamiltonian(p+np.array([0,0,sign*k]),m,B)
        g.append(-hi[0]/e2[0])
    intensities=[]
    for a,b in [(0,0),(0,1),(1,0),(1,1)]:
        amp=vertex[b]@g[0]@vertex[a]+vertex[a]@g[1]@vertex[b]
        if a==b:
            amp+=contact[a]
        intensities.append(float(np.linalg.norm(plus@amp@minus)**2/2))
    old=matter.response(np.array([[1.,0.,0.]]),w,m,B)[0][:,0]
    assert max(abs(np.array(intensities)-old)) < 1.e-10
    return dict(B_MeV=B,photon_spatial_momentum_MeV=k,
                flux_speed=math.sqrt(1-(w/(2*B))**2),
                xx_xy_yx_yy_MeV_inverse_squared=intensities,
                previous_linear_Maxwell_strengths=old.tolist())


def calculate():
    cfg=matter.read(HERE/"inputs.json")
    mass=matter.read(HERE/cfg["bands"])["reference_electron_mass_MeV"]
    q=cfg["face_calibration_momentum_MeV"]
    Q=cfg["held_out_body_momentum_MeV"]
    hop=cfg["physical_hopping_MeV"]
    t=cfg["outgoing_trial_momentum_MeV"]
    width=cfg["high_frequency_halfwidth_MeV_per_reading"]
    rows=[directions(B,lam,q,Q,t,mass,width) for B in hop for lam in cfg["lambda"]]
    for i in [0,2]:
        a,b=rows[i:i+2]
        assert (a["body_minus_trial_pair_MeV"]<0<b["body_minus_trial_pair_MeV"]
                and a["split_from_face_interval_MeV"][1]+4*width<b["split_from_face_interval_MeV"][0])
    # Uniform Taylor bounds for body direction using the full bandwidth interval.
    def cmin(x):
        return x*(1-x*x/(72*min(hop)**2))
    upper=t*Q*Q/(24*min(hop)**2)+mass**2*(1/cmin(t)+1/cmin(Q-t))/2
    x=cfg["lambda"][1]*Q*Q/(3*min(hop)**2)
    lower=cfg["lambda"][1]*cmin(Q)**3/(3*max(hop)**2*(1+math.sqrt(1+x)))
    assert lower>upper
    return dict(directional_rows=rows,uniform_body_pair_excess_MeV=lower-upper,
                axial_optics=[optical(B,cfg["axial_photon_energy_MeV"],mass) for B in hop])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate()
    if args.check:
        assert matter.agrees(out,matter.read(HERE/"results.json"))
        print("3689 link poles, independent calibration and axial matter readout verified")
    else:
        print(json.dumps(out,indent=2))
