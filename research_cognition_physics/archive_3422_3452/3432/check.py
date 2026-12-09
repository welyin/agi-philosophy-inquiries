"""Nonlinear cavity pressures, neighboring real hinges and two-load energetics."""
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent


def lap_symbol(n):
    one=4*np.sin(np.pi*np.arange(n)/n)**2
    return one[:,None,None]+one[None,:,None]+one[None,None,:]


def compliance(n,k0,kb,clamp):
    den=k0+kb*lap_symbol(n)
    if clamp:
        den[0,0,0]=np.inf
    return np.fft.ifftn(1/den).real


def geometry(a,length,rho):
    radius=np.sqrt(a*a-length**2/4)
    if not np.all(radius**2-a*a/4>rho**2):
        raise ValueError("readout crossed a triangular face boundary")
    angle=2*np.arcsin(a/(2*radius))
    return 2*np.pi-3*angle,3*a*rho/radius


class Array:
    def __init__(self,cfg,clamped,k0=None):
        self.n=cfg["period"]
        self.a=cfg["outer_rod_length"]
        self.g=cfg["photon_energy_times_length"]
        self.k0=cfg["total_on_site_stiffness"] if k0 is None else k0
        self.kb=cfg["stiffness_each_positive_direction_edge"]
        self.flat=np.sqrt(8/3)*self.a
        self.rho=cfg["cross_section_radius"]
        self.clamped=clamped
        self.green=compliance(self.n,self.k0,self.kb,clamped)

    def state(self,sources):
        centers=list(sources)
        occ=np.array(list(sources.values()),float)
        weights=np.array([[self.green[tuple(np.subtract(a,b)%self.n)] for b in centers] for a in centers])
        lengths=np.full(len(centers),self.flat)
        for _ in range(12):
            pressure=occ*self.g/lengths**2
            f=lengths-self.flat-weights@pressure
            step=np.linalg.solve(np.eye(len(occ))+weights*(2*pressure/lengths),f)
            lengths-=step
            if np.max(abs(step))<2.e-14:
                break
        pressure=occ*self.g/lengths**2
        grid=np.zeros((self.n,)*3)
        force=np.zeros_like(grid)
        for center,p in zip(centers,pressure):
            grid+=p*np.roll(self.green,center,axis=(0,1,2))
            force[center]=p
        edge_energy=0.
        spring_force=self.k0*grid.copy()
        for axis in range(3):
            dd=grid-np.roll(grid,1,axis=axis)
            edge_energy+=.5*self.kb*np.sum(dd*dd)
            spring_force+=self.kb*(dd-np.roll(dd,-1,axis=axis))
        clamp_force=-np.mean(force) if self.clamped else 0.
        assert np.max(abs(spring_force-force-clamp_force))<2.e-14
        if self.clamped:
            assert abs(grid.sum())<2.e-14
        assert np.min(self.flat+grid)>0
        deficit,polygon=geometry(self.a,self.flat+grid,self.rho)
        cavity=float(np.dot(occ,self.g/lengths))
        local=float(.5*self.k0*np.sum(grid**2))
        assert abs(.5*np.dot(pressure,lengths-self.flat)-local-edge_energy)<2.e-15
        return {"grid":grid,"deficit":deficit,"polygon":polygon,"total":cavity+local+edge_energy,
                "cavity":cavity,"onsite":local,"edges":float(edge_energy),
                "clamp_reaction_total":float(clamp_force*grid.size),"pressure":pressure}

    def read(self,state,pos):
        return {"index":list(pos),"extension":float(state["grid"][pos]),
                "deficit_radians":float(state["deficit"][pos]),
                "three_chord_time_ratio":float(state["polygon"][pos]/geometry(self.a,self.flat,self.rho)[1])}


def independent_relax(device,src,max_iter=200):
    grid=np.zeros((device.n,)*3)
    occ=np.zeros_like(grid)
    for i,n in src.items(): occ[i]=n
    spectral_max=device.k0+12*device.kb+2*occ.max()*device.g/(device.flat-.05)**3
    for _ in range(max_iter):
        force=occ*device.g/(device.flat+grid)**2-device.k0*grid
        for axis in range(3):
            force-=device.kb*(2*grid-np.roll(grid,1,axis)-np.roll(grid,-1,axis))
        if device.clamped: force-=force.mean()
        grid+=force/spectral_max
    return grid


def study(cfg,clamp):
    d=Array(cfg,clamp)
    source=tuple(cfg["single_source_coordinates"])
    single=d.state({source:1})
    twice=d.state({source:2})
    expected=d.g/d.flat
    planes=single["grid"].sum(axis=(1,2))
    gamma=np.arccosh(1+d.k0/(2*d.kb))
    axis=np.arange(d.n)
    infinite_images=(np.exp(-gamma*axis)+np.exp(-gamma*(d.n-axis)))/(1-np.exp(-gamma*d.n))
    plane_pred=single["pressure"][0]*(infinite_images/(2*d.kb*np.sinh(gamma))
                                     -(1/(d.n*d.k0) if clamp else 0))
    assert np.max(abs(planes-plane_pred))<3.e-16
    pairs=[]
    for b in cfg["other_source_x"]:
        target=(b,0,0)
        counts={source:1,target:1}
        two=d.state(counts)
        installed=d.g/(d.flat+single["grid"][target])
        interaction=two["total"]-2*single["total"]
        cross=d.green[target]
        assert interaction*cross<0 and (installed-expected)*cross<0
        assert np.max(abs(independent_relax(d,counts)-two["grid"]))<5.e-13
        pairs.append({"source_B":target,"bare_cross_compliance":cross,
                      "second_quantum_reservoir_input_at_fixed_pregeometry":installed,
                      "second_line_minus_empty":installed-expected,
                      "added_minimum_energy":two["total"]-single["total"],
                      "two_source_nonadditivity":interaction,
                      "release_work_second":single["total"]+installed-two["total"],
                      "final_cavity_energy":two["cavity"],"final_onsite_energy":two["onsite"],
                      "final_links_energy":two["edges"],"clamp_reaction_total":two["clamp_reaction_total"]})
    return {"single_cavity_pressure":single["pressure"][0],
            "cavity_energy":single["cavity"],"onsite_energy":single["onsite"],"edge_energy":single["edges"],
            "reservoir_energy_before_first_release":expected,"work_recovered_first":expected-single["total"],
            "clamp_reaction_total":single["clamp_reaction_total"],
            "ports":[d.read(single,tuple(p)) for p in cfg["read_ports"]],
            "twice_same_cell":d.read(twice,source),"planes_first_five":planes[:5].tolist(),
            "inverse_screening_length":gamma,"two_quantum_tests":pairs}


def bounds(cfg,clamp,b):
    n=cfg["period"]
    kb=cfg["stiffness_each_positive_direction_edge"]
    k0=cfg["total_on_site_stiffness"]
    err=cfg["independent_stiffness_half_error"]
    kmin,kmax=k0*(1-err),k0*(1+err)
    lo,hi=kb*(1-err)/kmax,kb*(1+err)/kmin
    samples=cfg["ratio_interval_cells"]
    width=(hi-lo)/samples
    vals=[compliance(n,1.,lo+(i+.5)*width,clamp)[b,0,0] for i in range(samples)]
    # lambda/(1+r*lambda)^2 <= 1/(4*r) for each Fourier mode.
    pad=width/(8*lo)
    extremes=[x/k for x in (min(vals)-pad,max(vals)+pad) for k in (kmin,kmax)]
    return {"x":b,"G_interval":[min(extremes),max(extremes)]}


def run(cfg):
    source=tuple(cfg["single_source_coordinates"])
    no_local=Array(cfg,True,k0=0.)
    control=no_local.state({source:1})
    return {"free_mean":study(cfg,False),"locked_mean":study(cfg,True),
            "one_percent_independent_spring_errors":
            {str(clamp):[bounds(cfg,clamp,b) for b in cfg["other_source_x"]] for clamp in (False,True)},
            "zero_onsite_plus_fixed_mean":{"clamp_reaction":control["clamp_reaction_total"],
                "ports":[no_local.read(control,p) for p in (source,(1,0,0),(3,0,0))]}}


def agree(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: agree(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): agree(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1.e-8,abs_tol=2.e-12),(a,b)


if __name__=="__main__":
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if "--check" in sys.argv:
        agree(result,json.loads(path.read_text(encoding="utf8")))
        print("3432 finite nonlinear hinge array, two-source work and boundary signs verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
