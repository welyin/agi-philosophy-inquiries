"""Laboratory one-real-photon rate: certified cylinder and direct original-bond trace."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("oriented",HERE.parent/"3680/independent_check.py")
LINK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LINK)


def check_sample(m,b,q,t,az):
    n=q/np.linalg.norm(q)
    a=np.cross(n,np.eye(3)[np.argmin(abs(n))])
    a/=np.linalg.norm(a)
    c=np.cross(n,a)
    v=a*math.cos(az)+c*math.sin(az)
    k=np.linalg.norm(q)
    def particle_hole(r):
        return t*q+r*v,(t-1)*q+r*v
    def deficit(r):
        p,l=particle_hole(r)
        return LINK.energy(m,b,p)+LINK.energy(m,b,l)-k
    lo,hi=1.,20.
    assert deficit(lo)<0<deficit(hi)
    for _ in range(45):
        r=(lo+hi)/2
        if deficit(r)>0:
            hi=r
        else:
            lo=r
    p,l=particle_hole(r)
    _,positive=np.linalg.eigh(LINK.hamiltonian(m,b,p))
    _,negative=np.linalg.eigh(LINK.hamiltonian(m,b,l))
    trans=[positive[:,4:].conj().T@LINK.vertex(b,l,(q,e))@negative[:,:4] for e in (a,c)]
    response=np.array([[np.vdot(i,j) for j in trans] for i in trans])
    assert np.max(abs(response.imag))<1.e-13
    min_trace=float(np.linalg.eigvalsh(response)[0])
    # Recompute Jacobian by energy differences instead of a symbolic band derivative.
    dr=.01
    jac=(deficit(r+dr)-deficit(r-dr))/(2*dr)
    assert 0<jac<.011
    return r,min_trace,r*min_trace/jac


def calculate():
    spec=json.loads((HERE.parent/"3674/inputs.json").read_bytes())
    thermo=json.loads((HERE.parent/"3676/inputs.json").read_bytes())
    m=spec["reference_electron_mass_MeV"]
    bmin,bmax=spec["minimum_hopping_MeV"],1.e6
    kmin,kmax=8200.,9200.
    tau=.49
    pmin=tau*kmin
    pmax=math.hypot((1-tau)*kmax,20.)
    dl=pmin**4/(36*bmax**2)*(1-pmax**2/(30*bmin**2))
    du=pmax**4/(12*bmin**2)
    speed_error=pmax**3/(6*bmin**2)
    emin=math.sqrt(pmin*pmin-du)
    emax=math.hypot(pmax,m)
    dmin,dmax=2*(1-speed_error)/emax,2*(20+speed_error)/emin
    assert dl>1+m*m and du<400+m*m and 0<dmin<dmax<.011
    trace=16*(m/kmax)**2*np.sinc(kmax/(2*np.pi*bmin))**2
    gamma=thermo["fine_structure"]*(1-2*tau)*trace/.011
    length=thermo["hbar_MeV_s"]*299792458/gamma
    numbers=[]
    for n in ([1,0,0],[1,1,1],[1,2,-3]):
        n=np.array(n)/np.linalg.norm(n)
        for k in (kmin,kmax):
            for b in (bmin,bmax):
                for t,az in [(tau,.37),(.5,1.71),(1-tau,2.8)]:
                    numbers.append(check_sample(m,b,k*n,t,az))
    data=np.array(numbers)
    assert data[:,1].min()>=trace and data[:,2].min()>=trace/.011
    return {"certified":{"min_deficit_correction_MeV2":dl,"max_deficit_correction_MeV2":du,
            "min_radial_derivative":dmin,"max_radial_derivative":dmax,
            "matrix_trace_lower":trace,"decay_width_MeV_lower":gamma,
            "mean_free_path_m_upper":length,
            "one_metre_log10_survival_upper":-1/(length*math.log(10))},
            "numerical_probe_only":{"cases":len(data),"min_shell_r_MeV":float(data[:,0].min()),
                "max_shell_r_MeV":float(data[:,0].max()),
                "min_polarization_eigenvalue":float(data[:,1].min()),
                "min_spectral_density_r_times_trace_over_jac_MeV":float(data[:,2].min())}}


def compare(new,old):
    if isinstance(new,dict):
        assert new.keys()==old.keys()
        for k in new:
            compare(new[k],old[k])
    else:
        assert math.isclose(new,old,rel_tol=5.e-7,abs_tol=0),(new,old)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=calculate()
    if parser.parse_args().check:
        compare(data,json.loads((HERE/"independent_results.json").read_bytes()))
        print("3686 original-bond polarization trace, moving shell and lifetime verified")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
