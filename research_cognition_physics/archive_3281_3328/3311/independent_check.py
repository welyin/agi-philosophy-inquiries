import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def compute(c):
    coupling = c["lambda"]
    cutoff = c["euclidean_momentum_cutoff_in_mass_units"]
    C = cutoff**2
    nodes,weights = np.polynomial.legendre.leggauss(72)
    unit,w=(nodes+1)/2,weights/2
    pref=coupling/(32*math.pi**2)

    def functions(y, finite):
        y=np.asarray(y,dtype=float)
        # Taylor reconstruct the renormalized zero-point term from its third derivative.
        upper=np.log1p(y)
        x=np.expm1(upper[...,None]*unit)
        shape=(C/(C+1+x))**2 if finite else 1.
        val=upper*np.sum(w*(y[...,None]-x)**2*shape,axis=-1)
        slope=2*upper*np.sum(w*(y[...,None]-x)*shape,axis=-1)
        return val,slope

    def direct(y):
        # Direct log determinant through the finite momentum ball, with analytic small-z remainder.
        h=math.log1p(C)
        s=np.expm1(h*unit)
        z=y/(1+s)
        zlow=np.minimum(z,0.01)
        remainder=np.where(z<.01,zlow**3*(1/3-zlow/4+zlow**2/5-zlow**3/6+
                                                 zlow**4/7-zlow**5/8), np.log1p(z)-z+z*z/2)
        return 2*h*np.dot(w,(1+s)*s*remainder)

    def bag(q):
        y=math.sqrt(q/2)
        phi,der=functions(y,True)
        no_cut,dinfty=functions(y,False)
        literal=(1+y)**2*math.log1p(y)-y-1.5*y*y
        assert math.isclose(no_cut,literal,rel_tol=2e-12)
        assert math.isclose(phi,direct(y),rel_tol=2e-10)
        ratio=phi/no_cut
        assert (C/(C+1+y))**2-1e-12<=ratio<=(C/(C+1))**2+1e-12
        return {"qbar":q,"y_center":y,"M_star_to_cutoff":math.sqrt(1+y)/cutoff,
                "infinite_cut_loop_over_B":pref*no_cut,"finite_cut_loop_over_B":pref*phi,
                "cutoff_suppression_factor":ratio,"slope_loop_over_tree":pref*der*(1+y)**2}

    lo,hi=1.,1e9
    for _ in range(55):
        mid=(lo+hi)/2
        if pref*functions(math.sqrt(mid/2),True)[0]<c["weak_core_tolerance"]:
            lo=mid
        else:
            hi=mid
    energy_upper=(hi+lo)/2
    mass_upper=2*((c["mass_to_cutoff_tolerance"]*cutoff)**2-1)**2
    amplitude_list=[bag(q) for q in c["bag_qbar"]]
    sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location("material_3308",HERE.parent/"3308"/"check.py")
    medium=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(medium)
    profiles=[]
    for q in c["profile_qbar"]:
        state=None
        for nrad in c["profile_grid"]:
            state=medium.solve(q,c["box"],nrad,state)
        obs=medium.observables(state,4.)
        r,u,s,omega=state
        y=2*(u/r)**2
        dy=np.gradient(np.r_[2*obs["central_f"]**2,y,0.],r[0])[1:-1]
        # In dimensionless coordinates classical densities have scale mu^4/lambda.
        measure=4*math.pi*r[0]*r**2
        lda=float(measure@functions(y,True)[0])*coupling/(64*math.pi**2)
        grad2=float(measure@(dy**2/(1+y)))*coupling/(384*math.pi**2)
        yc=2*obs["central_f"]**2
        phi,der=functions(yc,True)
        profiles.append({"qbar":q,"Q":q/coupling,"y_center":yc,"M_center_over_mu":math.sqrt(1+yc),
                         "M_center_over_cutoff":math.sqrt(1+yc)/cutoff,
                         "charged_field_center_over_cutoff":math.sqrt(yc/(2*coupling*C)),
                         "alternative_dim6_over_B":c["alternative_dimension_six_coefficient"]*yc**3/(4*coupling**2*C),
                         "center_loop_over_B":pref*phi,"center_slope_loop_over_tree":pref*der*(1+yc)**2,
                         "scaled_classical_energy":obs["E"],"scaled_local_loop_integral":lda,
                         "local_loop_fraction_of_energy":lda/obs["E"],
                         "scaled_two_derivative_infinite_cut_estimate":grad2,
                         "max_mass_gradient_over_mass_squared":float(np.max(abs(dy)/(2*(1+y)**1.5)))})
    return {"profile":profiles,"hard_bag_estimate":amplitude_list,"qbar_at_loop_tolerance":energy_upper,
            "qbar_at_mass_tolerance":mass_upper}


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
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=2e-10), (a,b)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=compute(json.loads((HERE/"independent_inputs.json").read_bytes()))
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3311 neutral determinant OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
