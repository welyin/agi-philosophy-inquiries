"""Thermal work and heat of the same matched exchange, comparing two flux preparations."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
spec=importlib.util.spec_from_file_location("fluxcell",ROOT/CFG["flux_code"])
cell=importlib.util.module_from_spec(spec)
spec.loader.exec_module(cell)


def modes(size,flux):
    site,hops,_=cell.data(CFG["shear"])
    mass=abs(np.diff(site)[0])/2
    c0=cell.magnetic_bonds(hops,False)
    cp=cell.magnetic_bonds(hops,True)
    bonds=(c0+cp)/2+np.exp(1j*flux)*(c0-cp)/2
    axis=[np.arange(size//2),np.arange(size//2),np.arange(size)]
    grid=2*np.pi/size*np.stack(np.meshgrid(*axis,indexing="ij"),axis=-1).reshape(-1,3)
    values=np.linalg.svd(np.einsum("kl,lab->kab",np.exp(-1j*grid@cell.STEPS.T),bonds),compute_uv=False)
    return np.sqrt(mass**2+values.ravel()**2)


def calorimetry(energies,temp,nb):
    # Two singular values per primitive cell, with +/- fermion levels and two charged boson signs.
    if temp==0:
        ground=float(2*np.mean((nb-1)*energies))
        return np.array([ground,ground,0.,0.])
    y=energies/temp
    x=np.exp(-y)
    f=x/(1+x)
    b=x/(-np.expm1(-y))
    energy=(nb-1)*energies + 2*energies*(f+nb*b)
    entropy=2*(np.log1p(x)+y*f+nb*(-np.log1p(-x)+y*b))
    free=(nb-1)*energies + 2*temp*(nb*np.log1p(-x)-np.log1p(x))
    capacity=2*y**2*(f*(1-f)+nb*b*(1+b))
    return 2*np.array([free.mean(),energy.mean(),entropy.mean(),capacity.mean()])


def compute():
    rows={}
    for n in CFG["meshes"]:
        e0,ep=[modes(n,x) for x in (0.,np.pi)]
        order={}
        for nb in CFG["boson_copies"]:
            trows={}
            for t in CFG["temperatures"]:
                cold=calorimetry(e0,t,nb)
                warm=calorimetry(ep,t,nb)
                work,change,entropy,cdiff=warm-cold
                assert abs(change-work-t*entropy)<2e-13
                trows[str(t)]={"reversible_matter_work_pi_minus_zero":work,
                               "matter_energy_change":change,"heat_into_matter":t*entropy,
                               "entropy_difference":entropy,"heat_capacity_difference":cdiff,
                               "zero_flux_heat_capacity":cold[3],"pi_flux_heat_capacity":warm[3]}
            order[str(nb)]=trows
        rows[str(n)]=order
    n=CFG["meshes"][-1]
    e0,ep=[modes(n,x) for x in (0.,np.pi)]
    check={}
    t=CFG["second_thermometer_temperature"]
    for nb in CFG["boson_copies"]:
        def work(t):
            return (calorimetry(ep,t,nb)-calorimetry(e0,t,nb))[0]
        dt=CFG["thermometer_step"]
        heat=-t*(work(t+dt)-work(t-dt))/(2*dt)
        direct=t*(calorimetry(ep,t,nb)-calorimetry(e0,t,nb))[2]
        assert abs(heat-direct)<7e-7
        # A calorimetric route that requires no flux sweep at nonzero T.
        # Delta F(T)=Delta E(0)-integral_0^T (T/t'-1) Delta C(t') dt'.
        nodes,weights=np.polynomial.legendre.leggauss(36)
        ts=t*(1+nodes)/2
        dc=np.array([calorimetry(ep,tt,nb)[3]-calorimetry(e0,tt,nb)[3] for tt in ts])
        held=work(0.)-t/2*np.dot(weights,(t/ts-1)*dc)
        assert abs(held-work(t))<5e-8
        check[str(nb)]={"held_temperature":t,"heat_from_two_work_measurements":heat,
                        "heat_from_occupations":direct,"work_from_heat_capacity":held,
                        "direct_work":work(t),"cold_calibration":work(0.)}
    _,_,h=cell.data(CFG["shear"])
    w0,wp=[cell.loops(CFG["shear"],f) for f in (False,True)]
    six=sum(6*(wp[i]-w0[i])*np.prod(h[list(ijk)]**2) for i,ijk in
            enumerate(itertools.combinations(range(4),3)))
    assert abs(float(np.mean(ep**6)-np.mean(e0**6))-six)<2e-12
    samples=[modes(n,phi) for phi in CFG["small_flux_steps"]]
    new={}
    for nb in CFG["boson_copies"]:
        def capacity_difference(temp):
            return (calorimetry(ep,temp,nb)-calorimetry(e0,temp,nb))[3]
        low,high=0.2,0.4
        assert capacity_difference(low)<0<capacity_difference(high)
        for _ in range(33):
            mid=(low+high)/2
            if capacity_difference(mid)>0:
                high=mid
            else:
                low=mid
        coeff=-60*(-1/1440+nb/90720)*six
        response=[temp**6*capacity_difference(temp) for temp in CFG["high_temperature_windows"]]
        assert abs(response[-1]-coeff)<.02*abs(coeff)
        c0=calorimetry(e0,t,nb)[0]
        curv=[2*(calorimetry(m,t,nb)[0]-c0)/phi**2 for m,phi in
              zip(samples,CFG["small_flux_steps"])]
        new[str(nb)]={"one_capacity_crossing_temperature":mid,"local_sixth_moment_from_loops":six,
                      "asymptotic_T6_delta_heat_capacity":coeff,"finite_T6_delta_heat_capacity":response,
                      "zero_flux_curvatures_at_held_temp":curv,"even_phi_richardson_curvature":(4*curv[1]-curv[0])/3}
    return {"thermal_flux_cases":rows,"independent_calorimetric_protocol":check,"local_loop_to_heat_capacity":new}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-7,atol=4e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    r=compute()
    p=ROOT/"results.json"
    if args.check:
        compare(r,json.loads(p.read_text()))
        print("3386 thermal work, heat, heat-capacity holdout and flux spectra verified")
    else:
        p.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf8")
