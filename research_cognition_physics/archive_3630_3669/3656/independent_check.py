"""Force of two induced neutral dipoles for three actual independent electric ports."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
E=C["field"]


def alpha(material, isotropic):
    a,b=[material["charge"]**2/(material["reduced_mass"]*w**2) for w in material["frequencies"]]
    return np.diag([a,a if isotropic else b,a if isotropic else b])


def setup(A,B,n,r,cap=math.inf):
    unit=np.eye(3)
    T=(3*np.outer(n,n)-unit)/(4*np.pi*r**3)
    common=np.vstack((unit,unit))
    matrix=np.block([[np.linalg.inv(A),-T],[-T,np.linalg.inv(B)]])+common@common.T/cap
    assert np.min(np.linalg.eigvalsh(matrix))>0
    # Columns are three separate labels, each with only its own impressed field.
    dip=np.linalg.solve(matrix,common*E)
    isolated=np.linalg.solve(matrix+np.block([[0*T,T],[T,0*T]]),common*E)
    potential=-.5*E*np.trace(common.T@(dip-isolated))
    radial=-3/r*np.trace(dip[:3].T@T@dip[3:])
    return float(potential),float(radial)


def analytic(a,b,r):
    t=np.array([2.,-1.,-1.])/(4*np.pi*r**3)
    # Cancel the exactly traceless leading contribution before numerical summation.
    a_delta=(a*b*(a+b)*t**2+2*(a*b)**2*t**3)/(1-a*b*t**2)
    energy=-E**2/2*a_delta.sum()
    pa=a*(1+b*t)/(1-a*b*t*t)
    pb=b*(1+a*t)/(1-a*b*t*t)
    force=-3*E**2/r*np.sum(t*(pa*pb-a*b))
    return energy,force


def compute():
    a,b=[alpha(m,True) for m in C["rotors"]]
    ar,br=a[0,0],b[0,0]
    x,z=np.eye(3)[0],np.eye(3)[2]
    isotropic={}
    for r in (4.,8.):
        u,force=analytic(ar,br,r)
        direct=setup(a,b,x,r)
        assert np.allclose(direct,[u,force],atol=3e-19,rtol=2e-6)
        assert np.allclose(setup(a,b,z,r),direct,atol=3e-19,rtol=2e-6)
        finite_source=setup(a,b,x,r,cap=10.)
        leading=-3*E**2*ar*br*(ar+br)/(4*np.pi*r**3)**2
        cp=-3*23/(4*np.pi)*(ar/(4*np.pi))*(br/(4*np.pi))/r**7
        isotropic[str(int(r))]=dict(field_contrast_energy=u,radial_force=force,leading_energy=leading,
              fixed_uniform_flux_port_C10=dict(energy=finite_source[0],force=finite_source[1]),
              retarded_zero_field_CP_asymptote=cp)
    A,B=[alpha(m,False) for m in C["rotors"]]
    axes={}
    for name,n in (("along_both_axes",x),("perpendicular",z)):
        r=8.
        en,fr=setup(A,B,n,r)
        T=(3*np.outer(n,n)-np.eye(3))/(4*np.pi*r**3)
        leading=-E**2*np.trace(A@T@B)
        axes[name]=dict(energy=en,force=fr,leading_energy=leading)
    assert axes["along_both_axes"]["force"]<0<axes["perpendicular"]["force"]
    return dict(isotropic_polarizabilities=[ar,br],isotropic=isotropic,
                ratio_8_to_4=dict(energy=isotropic["8"]["field_contrast_energy"]/isotropic["4"]["field_contrast_energy"],
                                  force=isotropic["8"]["radial_force"]/isotropic["4"]["radial_force"]),
                anisotropic_actual_axes_at_8=axes,
                crossover_estimate_CP_vs_field=23/(4*np.pi*E**2*(ar+br)),
                added_dark_mass_example=dict(old_mass=C["rotors"][1]["mass"],added_mass=5,
                                             unchanged_force_ratio=1,
                                             acceleration_ratio=C["rotors"][1]["mass"]/(C["rotors"][1]["mass"]+5)))


def compatible(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(compatible(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(map(compatible,a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-22)


if __name__=="__main__":
    data=compute()
    path=HERE/"independent_results.json"
    if "--check" in sys.argv:
        if not compatible(data,json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3656 independent mismatch")
        print("3656 independent verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
