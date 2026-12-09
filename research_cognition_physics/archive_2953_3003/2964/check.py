"""Integer Hall scalar orbitals. Sphere Fermi counts and finite-time metric interferometer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def fillings(flux, splitting, curved=True, curvature_coupling=0):
    theta=CFG["max_kBT_over_hbaromega"]
    margin=(CFG["chemical_halfwidth"] + CFG["splitting_halfwidth"]/2
            + CFG["sphere_extra_single_energy_halfwidth"])
    mu=CFG["chemical_potential"]
    filled=[]
    expected=0.
    defect=0.
    gap=math.inf
    tail_start=5
    for n in range(tail_start):
        dim=flux+2*n+1 if curved else flux
        base=n+.5+(n*(n+1)+2*curvature_coupling)/flux if curved else n+.5
        for spin in [-1,1]:
            e=base+spin*splitting/2
            gap=min(gap,abs(e-mu))
            if e<mu:
                filled.append([n,"up" if spin==-1 else "down",dim])
            expected+=dim/(1+math.exp((e-mu)/theta))
            defect+=dim*math.exp(-(abs(e-mu)-margin)/theta)
    # Infinite n>=5; discard the positive curvature term and bound both branches by the lower one.
    r=math.exp(-1/theta)
    first=math.exp(-(tail_start+.5-splitting/2-mu-margin)/theta)
    tail=2*first*((flux+2*tail_start+1)/(1-r)+2*r/(1-r)**2)
    return {"filled":filled,"T0_particle_count":sum(x[2] for x in filled),
            "expected_count_Tmax_to_negligible_tail":expected,
            "minimum_central_gate_gap":gap, "worst_expected_number_of_defects_upper":defect+tail,
            "omitted_tail_upper":tail}


def segment(x0,y0,x1,y1,duration):
    vx=(x1-x0)/duration
    vy=(y1-y0)/duration
    A=1+vx*math.sinh(y0)/2
    B=-vx*math.cosh(y0)/2+1j*vy/2
    G=np.array([[-1j*A,-1j*B],[1j*B.conjugate(),1j*A]])
    om=math.sqrt(A*A-abs(B)**2)
    return math.cos(duration*om)*np.eye(2) + (math.sin(duration*om)/om)*G


def relative(X,Y):
    corners=[(0,0),(X,0),(X,Y),(0,Y),(0,0)]
    def loop(points):
        M=np.eye(2)
        for p,q in zip(points,points[1:]):
            M=segment(*p,*q,CFG["each_edge_duration_inverse_omega"])@M
        return M
    M=np.linalg.solve(loop(corners[::-1]),loop(corners))
    assert abs(abs(M[0,0])**2-abs(M[0,1])**2-1) < 3e-12
    return M[0,0]


def matrix_curvatures():
    # Exact interior action: n=0,1 connects only to n+2 within this truncation.
    annih=np.diag(np.sqrt(np.arange(1,7)),1)
    aa=annih@annih
    k1=(aa.T+aa)/4
    k2=(aa.T-aa)/(4j)
    result=(1j*(k1@k2-k2@k1)).diagonal()[:2].real
    assert np.allclose(result,[.25,.75])
    return list(result)


def compute():
    X,Y,dx=CFG["X"],CFG["Y"],CFG["coordinate_halfwidth"]
    nf=CFG["flat_torus_flux"]
    ref=CFG["calibration_flux_integer"]
    vals=list(CFG["phases"].values())
    sphere={}
    for flux in [ref,CFG["holdout_flux_integer"]]:
        pair=[fillings(flux,d) for d in vals]
        assert [a["T0_particle_count"] for a in pair]==[2*flux+2,2*flux+4]
        assert max(a["worst_expected_number_of_defects_upper"] for a in pair)<.002
        sphere[str(flux)]={"radius_m":CFG["calibration_radius_m"]*math.sqrt(flux/ref),"phases":pair}
    flat=[fillings(nf,d,curved=False) for d in vals]
    assert all(row["T0_particle_count"]==2*nf for row in flat)
    orbitals=matrix_curvatures()
    # Certified interpolate over both control coordinates via group norm bounds for 8 segments.
    Xmax,Ymax=X+dx,Y+dx
    Bsum=Xmax*(1+math.cosh(Ymax))+2*Ymax
    boundX=math.exp(Bsum)*(1+math.exp(Ymax))
    boundY=math.exp(Bsum)*(2+Xmax*math.exp(Ymax))
    grid=CFG["phase_grid_subintervals"]
    alphas=[relative(x,y) for x in np.linspace(X-dx,X+dx,grid+1) for y in np.linspace(Y-dx,Y+dx,grid+1)]
    center=relative(X,Y)
    scan=[]
    for power,bar_s in [(nf,.5),(2*nf,1.)]:
        mesherr=power*(boundX+boundY)*dx/grid+1e-9
        phase=power*np.angle(alphas)
        control=CFG["additional_differential_phase_halfwidth_rad"]
        analytic=2*(2*nf)*(bar_s/2)*X*math.sinh(Y)
        scan.append({"mean_orbital_spin":bar_s,"curvature_per_carrier":bar_s/2,
                     "adiabatic_forward_minus_reverse_phase":analytic,
                     "exact_finite_duration_phase":power*float(np.angle(center)),
                     "finite_duration_ideal_visibility":abs(center)**(-power),
                     "grid_interpolation_error_bound_rad":mesherr,
                     "detector_phase_range":[min(phase)-mesherr-control,max(phase)+mesherr+control]})
    assert scan[1]["detector_phase_range"][0]>scan[0]["detector_phase_range"][1]
    competitor=[fillings(ref,delta,curvature_coupling=CFG["scalar_curvature_competitor"])
                ["T0_particle_count"] for delta in vals]
    assert competitor==[41,41]
    return {"sphere":sphere,"flat":flat,"LL_orbital_curvatures":orbitals,"rotated_shear_readings":scan,
            "scalar_curvature_competitor_T0_sphere_counts_N40":competitor}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    elif isinstance(a,(float,int)):
        tol = 0 if 0 < abs(a) < 1e-8 else 2e-12
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=tol)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    opt=parser.parse_args()
    path=HERE/"results.json"
    now=compute()
    if opt.write:
        path.write_text(json.dumps(now,indent=2)+"\n",encoding="utf-8")
    else:
        verify(json.loads(path.read_text(encoding="utf-8")),now)
        print("2964 spherical counts and finite-time Hall shear verified")
