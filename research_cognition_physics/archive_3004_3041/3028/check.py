"""Spectral calibration of a shared physical contact and unfit geometry exchange."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def gateway(energies, shifted, dose):
    return -np.array([np.prod(e-shifted)/(dose*np.prod(e-np.delete(energies,i)))
                      for i,e in enumerate(energies)])


def calibrate(c):
    e=np.array(c["base_levels"])
    mu=np.array(c["gate_levels"])
    h=c["gate_dose"]
    eps=c["spectral_total_energy_halfwidth"]
    w=gateway(e,mu,h)
    assert min(w)>0 and abs(sum(w)-1)<1e-12
    # Product intervals bound each residue separately, including independent uncertainty in e_i.
    boxes=[]
    for i in range(len(e)):
        num=[(e[i]-x-2*eps,e[i]-x+2*eps) for x in mu]
        den=[(e[i]-x-2*eps,e[i]-x+2*eps) for j,x in enumerate(e) if j!=i]
        assert all(a*b>0 for a,b in num+den)
        vals=[-math.prod(x)/(h*math.prod(y)) for x in itertools.product(*num) for y in itertools.product(*den)]
        boxes.append([min(vals),max(vals)])
    v=np.sqrt(w)
    P=np.outer(v,v)
    vecerr=math.sqrt(sum(max(abs(math.sqrt(x)-vi) for x in box)**2 for box,vi in zip(boxes,v)))
    z=c["bounded_stroke"]
    beta=c["common_force_offset"]
    observations=[np.array(r)-sign*z*beta for r,sign in zip(c["two_opposed_gate_compensated_spectra"],(-1,1))]
    origin=np.mean(e)
    m2=lambda arr: np.sum((arr-origin)**2)
    measured=max(0.,(sum(m2(o) for o in observations)-2*m2(e))/(2*z*z))
    delta=eps+c["operator_remainder_halfwidth"]
    err=lambda arr: 2*delta*np.sum(abs(arr-origin))+len(e)*delta**2
    rms_bound=math.sqrt(measured+(sum(err(o) for o in observations)+2*err(e))/(2*z*z))
    force=c["registered_slope"]*P+beta*np.eye(len(e))
    b_error=rms_bound+2*abs(c["registered_slope"])*vecerr
    return e,force,dict(weights=w.tolist(),weight_bounds=boxes,opposed_pencil_HS_bound=rms_bound,
        calibrated_force_error=b_error,new_dose_spectrum=np.linalg.eigvalsh(np.diag(e)+c["new_gate_dose"]*P).tolist(),
        independent_force_line_weights=[float(force[j,0]**2) for j in (1,2)])


def sine_matrix(size,d,z):
    # Exact projection of z*sin(s/z), not the sine of a cropped position.
    u=d/z
    result=np.zeros((size,size))
    for j in range(size):
        for q in range((j+1)%2,size,2):
            scale=z*math.exp(-u*u/2)*math.sqrt(math.factorial(j)*math.factorial(q))
            result[j,q]=scale*sum((1j*u)**(j+q-2*l)/(math.factorial(j-l)*math.factorial(q-l)*math.factorial(l))
                                  for l in range(min(j,q)+1)).imag
    return result


def combined(prior,c,energies,force,pairs,levels):
    m,L,d=c["nominal_mass"],c["ring_length"],c["shape_zero_point"]
    w=math.hypot(m,2*math.pi/L)
    old,labels,A,B=prior.matrix(c["physical_band_maximum"],pairs,levels,m,L,2*w,d)
    zz=sine_matrix(levels,d,c["stroke"])
    H=np.kron(np.eye(3),old)+np.kron(np.diag(energies),np.eye(len(old)))+np.kron(force,np.kron(np.eye(len(labels)),zz))
    return H,labels,A,B


def tail(prior,limit,levels,u):
    ratio=u*math.sqrt(limit+1)/(limit+1-(levels-1))
    assert ratio<1
    return math.sqrt(sum(prior.exponential(limit,q,u)**2 for q in range(levels))/(1-ratio**2))


def evolve(prior,c,e,F,pairs,levels,time,certify):
    H,labs,_,_=combined(prior,c,e,F,pairs,levels)
    energies,v=np.linalg.eigh(H)
    amp=v[1]
    psi=v@(np.exp(-1j*energies*time)*amp)
    i=labs.index((0,1,0))*levels
    j=2*len(labs)*levels
    results=dict(original_pair=float(abs(psi[i])**2),new_upper=float(abs(psi[j])**2),
                 shape_return=float(abs(psi[1])**2),normalized_norm=float(np.linalg.norm(psi)),
                 initial_energy=float(H[1,1]),end_energy=float(np.vdot(psi,H@psi).real))
    assert abs(results["end_energy"]-H[1,1])<2e-12
    if certify:
        ext=levels+8
        direct,others,A,B=combined(prior,c,e,F,pairs+1,ext)
        keep=np.array([((l*len(others)+others.index(a))*ext+s) for l in range(3) for a in labs for s in range(levels)])
        outside=np.ones(len(direct),dtype=bool)
        outside[keep]=False
        overlaps=(direct[outside][:,keep]@v)*amp
        G=overlaps.T@overlaps
        avg=float(np.sum(G*np.sinc(np.subtract.outer(energies,energies)*time/math.pi)))
        d,z=c["shape_zero_point"],c["stroke"]
        assert avg >= 0
        bound=time*(math.sqrt(avg)+
            tail(prior,ext,levels,d)*(np.linalg.norm(A,np.inf)+np.linalg.norm(B,np.inf))+
            z*tail(prior,ext,levels,d/z)*np.linalg.norm(F,np.inf))
        results["state_projection_bound"]=bound
    return results


def compute(c):
    spec=importlib.util.spec_from_file_location("round3025",HERE/c["first_implementation"])
    prior=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    ref=json.loads((HERE/c["first_material"]).read_bytes())
    ref["stroke"]=c["bounded_stroke"]
    e,F,read=calibrate(c)
    d=ref["shape_zero_point"]
    w=math.hypot(ref["nominal_mass"],2*math.pi/ref["ring_length"])
    g_electrical=d*ref["nominal_mass"]**2/w
    g_loaded=d*F[0,2]
    time=math.pi/(2*math.hypot(g_loaded,g_electrical))
    outputs=[evolve(prior,ref,e,F,*mesh,time,i==len(c["meshes"])-1) for i,mesh in enumerate(c["meshes"])]
    error=time*(c["spectral_total_energy_halfwidth"]+c["bounded_stroke"]*read["calibrated_force_error"]
                +c["operator_remainder_halfwidth"])+outputs[-1]["state_projection_bound"]
    # These two budgets are for Hamiltonian uncertainty and numerical tails, prior scaffold exact.
    assert error<.08 and outputs[-1]["new_upper"]-error>.20 and outputs[-1]["original_pair"]-error>.40
    # An isospectral moving orbital frame changes the off-diagonal force derivative.
    gap=e[2]-e[0]
    K=np.zeros((3,3))
    K[2,0]=-F[2,0]/(e[0]-e[2])
    K[0,2]=-K[2,0]
    alternative=F+K@np.diag(e)-np.diag(e)@K
    assert abs(alternative[2,0])<1e-14
    return dict(calibration=read,selected_time=time,spectroscopic_matrix_elements=[g_electrical,g_loaded],
                cutoffs=outputs,registered_H_and_cutoff_probability_error=error,
                generator_of_isospectral_rotating_frame=float(K[2,0]))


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
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=1e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=ap.parse_args()
    values=compute(json.loads((HERE/"inputs.json").read_bytes()))
    p=HERE/"results.json"
    if args.write:
        with p.open("x",encoding="utf8") as f:
            f.write(json.dumps(values,indent=2,allow_nan=False)+"\n")
    else:
        compare(values,json.loads(p.read_bytes()))
        print("3028: two spectra, opposed strokes, both loads and finite autonomous readouts verified")
