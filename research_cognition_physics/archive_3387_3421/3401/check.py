"""Direct weak-link experiments with a three-station material reading on a finite 4D torus."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
KAPPA = CFG["kappa"]
TAGS = CFG["tagged_flavors"]
LAMBDA = CFG["local_damping"]


def coefficient(g):
    determinant = np.linalg.det(np.eye(3) + LAMBDA*g).real
    return -TAGS*(TAGS*TAGS-1)*g[0,1].real*g[1,2].real*g[2,0].real/(2*determinant**(TAGS+2))


def conditional(g):
    guarded = np.linalg.solve(np.eye(3)+LAMBDA*g, g)
    prob = np.linalg.det(np.eye(3)+LAMBDA*g).real**-TAGS
    j = -prob*TAGS*(TAGS*TAGS-1)*(guarded[0,1]*guarded[1,2]*guarded[2,0]).imag
    alt = -TAGS*(TAGS*TAGS-1)*(g[0,1]*g[1,2]*g[2,0]).imag / (
        np.linalg.det(np.eye(3)+LAMBDA*g).real**(TAGS+2))
    assert abs(j-alt)<1e-16
    return j


def small_box():
    size = CFG["small_torus"]
    mom = np.ix_(*[2*np.pi*np.arange(size)/size]*4)  # time, x, y, z
    den = 1 - 2*KAPPA*sum(np.cos(p) for p in mom)
    sites = [(0,0,0,0), (0,1,0,0), (0,1,0,1)]
    delta = np.zeros((size,)*4 + (3,), complex)
    for j, site in enumerate(sites):
        delta[site+(j,)] = 1
    def free(rhs):
        return np.fft.ifftn(np.fft.fftn(rhs,axes=(0,1,2,3))/den[...,None],axes=(0,1,2,3))
    base = free(delta)
    g = np.array([base[site] for site in sites])
    c = coefficient(g)
    g1 = g[0,1].real
    coord = np.ix_(*[np.arange(size)]*4)
    k = 2*np.pi*CFG["spatial_index"]/size
    def actual(amplitude, integer_time_mode):
        phase = amplitude*np.sin(k*(coord[1]-.5) + coord[0]*2*np.pi*integer_time_mode/size)
        forward = np.expm1(1j*phase)[...,None]
        def perturb(x):
            return -KAPPA*(forward*np.roll(x,-1,axis=3) + forward.conj()*np.roll(x,1,axis=3))
        # Only z links are phased, with no z-dependence. Exact resolvent via a converged iteration.
        x = base
        for _ in range(80):
            new = base - free(perturb(x))
            if np.max(np.abs(new-x)) < 5e-16:
                return conditional(np.array([new[site] for site in sites]))
            x = new
        raise ArithmeticError("Tagged resolvent failed to converge")
    field = []
    mixed = []
    finite = []
    for n in range(size):
        shifted = np.roll(den,(-n,-CFG["spatial_index"]),axis=(0,1))
        kzz = 2*KAPPA*g1-4*KAPPA**2*np.mean(np.sin(mom[3])**2/(den*shifted))
        b = 2*math.sin(k/2)
        epsilon = CFG["weak_phase"]
        weak = actual(epsilon,n)/epsilon
        full = actual(CFG["finite_phase"],n)
        field.append(float(b*b/kzz))
        mixed.append(float(b*weak/kzz))
        predicted = float(c*b*(1-kzz/(2*KAPPA*g1)))
        assert abs(weak-predicted)<3e-10
        finite.append({"mode":n,"weak_material_slope":weak,"predicted_slope":predicted,
                       "finite_material_mean":full})
    ftime = np.fft.ifft(field).real
    mtime = np.fft.ifft(mixed).real
    holds = [{"time":t,"magnetic":float(ftime[t]),"mixed_from_full_resolvents":float(mtime[t]),
              "mixed_predicted":float(c*ftime[t])} for t in range(1,size//2+1)]
    return {"calibration":c,"frequency_perturbations":finite,"positive_time_holdouts":holds}


def periodic_holdout():
    old = json.loads((HERE/CFG["independent_magnetic_times"]).read_text(encoding="utf8"))
    old = old["all_four_directions_finite"]
    size = old["space_and_time_period"]
    px,py,pz = np.ix_(*[np.arange(size)*2*np.pi/size]*3)
    char = np.arccosh(1/(2*KAPPA) - np.cos(px)-np.cos(py)-np.cos(pz))
    kernel = 1/(2*KAPPA*np.sinh(char)*np.tanh(size*char/2))
    g0, g1, gd = (float(np.mean(kernel*q)) for q in [1,np.cos(px),np.cos(px+pz)])
    g = np.array([[g0,g1,gd],[g1,g0,g1],[gd,g1,g0]])
    c = coefficient(g)
    return {"size":size,"g0":g0,"g1":g1,"g_diagonal":gd,"coefficient":c,"windows":
            [{"time":h["time"],"magnetic_from_previous_sample":h["finite_torus"],
              "predicted_mixed":float(c*h["finite_torus"])} for h in old["positive_time"]]}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-8,abs_tol=1e-14)


if __name__=="__main__":
    result={"finite_periodic_box":small_box(),"unfitted_larger_box":periodic_holdout()}
    dest=HERE/"results.json"
    if "--check" in sys.argv:
        assert compare(result,json.loads(dest.read_text(encoding="utf8")))
        print("Verified directly biased matter triangles, contact subtraction, nonzero-time identity.")
    else:
        dest.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
