"""Hydrogen dipole resolvent, two retarded links, and the irreducible triangle."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
DATA=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def spectrum(size):
    n=np.arange(size,dtype=float)
    diag=(n+2)/(n+1)
    edge=-.5*np.sqrt((n[:-1]+4)/(n[:-1]+2))
    inverse_gap,vec=np.linalg.eigh(np.diag(diag)+np.diag(edge,1)+np.diag(edge,-1))
    weights=vec[0]**2
    assert abs(weights.sum()-1)<5e-14
    return 1/inverse_gap,weights


def response(gaps,strength,xi,reduced_mass=1.,real=False):
    numerator=strength/reduced_mass
    delta2=(reduced_mass*gaps)**2
    argument=xi[:,None]**2
    return np.sum(numerator/(delta2+(-argument if real else argument)),axis=1)


def imaginary_grid(count):
    x,w=np.polynomial.legendre.leggauss(count)
    return (1+x)/(1-x),2*w/(1-x)**2


def pair(xi,w,alpha,r):
    x=xi*r/DATA["c_au"]
    p=3+6*x+5*x**2+2*x**3+x**4
    dp=6+10*x+6*x**2+4*x**3
    kernel=w*alpha**2*np.exp(-2*x)/math.pi
    c6_r=float(kernel@p)
    f7=float(kernel@((6+2*x)*p-x*dp))
    return -c6_r/r**6,-f7/r**7


def triangle(xi,w,alpha,r,angle):
    # Divide out d^-3 from each leg, restoring R^-9 U via the length ratios.
    th=math.radians(angle)
    coords=np.array([[0.,0.,0.],[1.,0.,0.],[math.cos(th),math.sin(th),0.]])
    matrices=[]
    for i,j in ((0,1),(1,2),(2,0)):
        edge=coords[j]-coords[i]
        length=np.linalg.norm(edge)
        n=edge/length
        x=xi*r*length/DATA["c_au"]
        mat=((1+x+x*x)[:,None,None]*np.eye(3)
             -(3+3*x+x*x)[:,None,None]*np.outer(n,n))
        matrices.append(mat*(np.exp(-x)/length**3)[:,None,None])
    kernel=np.trace(matrices[0]@matrices[1]@matrices[2],axis1=1,axis2=2)
    return float(w@(alpha**3*kernel))/math.pi


def first_root(xi,w,alpha,r):
    left,right=90.,160.
    assert triangle(xi,w,alpha,r,left)>0>triangle(xi,w,alpha,r,right)
    for _ in range(42):
        mid=(left+right)/2
        if triangle(xi,w,alpha,r,mid)>0:
            left=mid
        else:
            right=mid
    return (left+right)/2


def calc():
    c=DATA["c_au"]
    mu_h=DATA["proton_over_electron_mass"]/(1+DATA["proton_over_electron_mass"])
    mu_d=DATA["deuteron_over_electron_mass"]/(1+DATA["deuteron_over_electron_mass"])
    optical=2*math.pi*c*DATA["bohr_radius_nm"]/DATA["shock_tube_wavelength_nm"]
    convergence=[]
    for size in DATA["bases"]:
        gaps,weights=spectrum(size)
        for order in DATA["imaginary_frequency_quadrature"]:
            xi,w=imaginary_grid(order)
            alpha=response(gaps,weights,xi)
            c6=float((3/math.pi)*(w@(alpha**2)))
            c9=float((3/math.pi)*(w@(alpha**3)))
            c6_sum=float(1.5*np.sum(np.outer(weights/gaps,weights/gaps)/(gaps[:,None]+gaps)))
            assert abs(c6-c6_sum)<2e-12
            polar=response(gaps,weights,np.array([optical]),mu_h,real=True)[0]
            ah=response(gaps,weights,xi,mu_h)
            convergence.append({"basis":size,"quadrature":order,"C6":c6,"C9":c9,
                                "H_587nm":float(polar),"H_triangle_root_R300":first_root(xi,w,ah,300)})
    assert abs(c6-DATA["independent_infinite_mass_C6"])<3e-9
    assert abs(c9-DATA["independent_infinite_mass_C9"])<2e-10
    a0=4.5/mu_h**3
    c6h=c6/mu_h**5
    c7h=23*c*a0**2/(4*math.pi)
    ad=response(gaps,weights,xi,mu_d)
    tables=[]
    for r in DATA["R_a0"]:
        e,f=pair(xi,w,ah,r)
        ed,fd=pair(xi,w,ad,r)
        h=r*1e-5
        numeric=-(pair(xi,w,ah,r+h)[0]-pair(xi,w,ah,r-h)[0])/(2*h)
        assert abs(numeric/f-1)<3e-9
        tables.append({"R":r,"E_Eh":e,"force_Eh_per_a0":f,"coherent_frequency_Hz":e*DATA["hartree_over_h_Hz"],
                       "effective_C6":-e*r**6,"relative_to_London":-e*r**6/c6h,
                       "relative_to_retarded_asymptote":-e*r**7/c7h,"local_energy_exponent":r*f/e,
                       "DD_over_HH_energy":ed/e,"DD_over_HH_force":fd/f})
    angle_rows=[]
    for r in DATA["triangle_side_a0"]:
        angles={str(t):triangle(xi,w,ah,r,t) for t in DATA["triangle_holdout_angles_degrees"]}
        angle_rows.append({"R":r,"root_degrees":first_root(xi,w,ah,r),
                           "scaled_connected_energy_R9":angles})
    static_angle=math.degrees(math.acos((1-math.sqrt(11/3))/2))
    assert abs(first_root(xi,w,ah,1e-4)-static_angle)<1e-8
    measured,error=DATA["measured_dynamic_polarizability_a03"]
    dhf=DATA["hydrogen_1s_hyperfine_Hz"]/DATA["hartree_over_h_Hz"]
    rb_measured=DATA["Rb_measured_abs_C6_over_h_GHz_um6"]
    rb_computed=DATA["Rb_paper_calculated_abs_C6_over_h_GHz_um6"]
    return {"infinite_mass":{"C6":c6,"C9":c9,"C9_from_static_single_line_at_same_C6":.75*4.5*c6,
                             "analytic_nonretarded_zero_deg":static_angle},
            "hydrogen":{"mu":mu_h,"alpha_static":a0,"C6":c6h,"C7":c7h,
                        "alpha_real_at_587nm":float(polar),"difference_over_reported_stat":float((polar-measured)/error),
                        "singlet_estimated_magnetic_C6_ignoring_nuclear_moment":3/(16*c**4*dhf)},
            "isotope_limits_DD_over_HH":{"near":(mu_h/mu_d)**5,"far":(mu_h/mu_d)**6},
            "pair":tables,"triplet":angle_rows,"convergence":convergence,
            "independent_nonretarded_E2_correction_relative_R30":DATA["independent_infinite_mass_C8"]/(c6*30**2),
            "Rb_n62_to_53_abs_C6_ratio":{"experiment":rb_measured["62"][0]/rb_measured["53"][0],
                                          "paper_atomic_calculation":rb_computed["62"]/rb_computed["53"],
                                          "simple_n11":(62/53)**11}}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):
            same(u,v)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=1e-25),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=calc()
    path=HERE/"results.json"
    if args.check:
        same(out,json.loads(path.read_text(encoding="utf-8")))
        print("3529 verified: Coulomb resolvent, retarded connected force, three-atom angle and optical check")
    else:
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
