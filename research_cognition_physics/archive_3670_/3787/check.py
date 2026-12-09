"""Periodic integer flux 6/7, unchanged filter, canonical density profiles."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
def module(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE/path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

old = module("original_sheet", "../3782/check.py")
poly = module("fixed_polynomial", "../3784/independent_check.py")
HK = 6.62607015e-34/1.380649e-23


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


class Sample:
    def __init__(self, flux, settings, pin):
        self.sh = old.ChargedSheet(*settings["size"], 1)
        nx, ny = settings["size"]
        self.flux = flux
        self.penalty = settings["high_band_cost_V"]
        self.center = -(1+math.sqrt(3))/2
        self.scale = settings["single_particle_spectral_radius_about_midgap"]
        self.degree = settings["majority_polynomial_degree"]
        self.v_hz = settings["interaction_over_h_GHz"]*1e9
        self.u = pin["pin_amplitude_over_V"]
        ids = np.arange(nx*ny)
        self.x, self.y = ids%nx, ids//nx
        self.occ = ((self.sh.r[:,None]==ids).astype(float)+(self.sh.s[:,None]==ids))
        self.nx, self.ny = nx, ny
        self.xnext = (self.x+1)%nx + nx*self.y
        self.ynext = self.x + nx*((self.y+1)%ny)

    def hopping(self, tx, ty):
        nx, ny, flux = self.nx, self.ny, self.flux
        ids = np.arange(nx*ny)
        ax = np.where(self.x==nx-1, tx-2*np.pi*flux*self.y/ny, 0.)
        ay = 2*np.pi*flux*self.x/(nx*ny)+np.where(self.y==ny-1, ty, 0.)
        ux, uy = np.exp(1j*ax), np.exp(1j*ay)
        face = ux*uy[self.xnext]*ux[self.ynext].conj()*uy.conj()
        assert np.max(abs(face-np.exp(2j*np.pi*flux/(nx*ny)))) < 1e-12
        h = np.zeros((nx*ny,nx*ny),complex)
        h[self.xnext, ids] = -ux
        h[self.ynext, ids] = -uy
        return h+h.conj().T

    def filter(self, raw):
        x = (np.array(raw)-self.center)/self.scale
        small = np.array([poly.small_tail_and_slope(v,self.degree)[0] for v in x])
        return self.penalty*np.where(x<0, small, 1-small)

    def matrices(self, tx, ty):
        raw, orbit = np.linalg.eigh(self.hopping(tx, ty))
        flat = self.filter(raw)
        h = self.sh.pair_hamiltonian((orbit*flat)@orbit.conj().T)+np.diag(self.sh.contact)
        return raw, flat, h

    def masks(self, cell, radii):
        x,y = cell
        dx,dy = abs(self.x-x), abs(self.y-y)
        dist = np.minimum(dx,self.nx-dx)+np.minimum(dy,self.ny-dy)
        return [dist<=r for r in radii]


def static(sample, tx, ty, cell, temps, radii):
    raw, flat, bare = sample.matrices(tx,ty)
    empty, base = np.linalg.eigh(bare)
    index = cell[0]+cell[1]*sample.nx
    levels, pin = np.linalg.eigh(bare+np.diag(sample.u*sample.occ[:,index]))
    masks = sample.masks(cell,radii)
    result = {}
    for t in temps:
        def distribution(v,e):
            w=np.exp(-(e-e[0])*(HK*sample.v_hz/t))
            w/=w.sum()
            return (abs(v)**2@w)@sample.occ, w
        n0, w0 = distribution(base,empty)
        npin, w = distribution(pin,levels)
        rows=[]
        for mask in masks:
            m = int(mask.sum())
            n = float(npin[mask].sum())
            free = float(n0[mask].sum())
            rows.append({"sites":m,"pinned_electrons":n,"unpinned_electrons":free,
                         "pin_induced_deficit_e":free-n,
                         "fixed_two_e_uniform_deficit_e":2*m/18-n,
                         "assumed_one_third_per_flux_deficit_e":sample.flux*m/54-n})
        result[str(t)]={"unpinned_profile":n0.reshape(3,6).tolist(),
                        "pinned_profile":npin.reshape(3,6).tolist(),
                        "unpinned_first_seven_weight":float(w0[:7].sum()),
                        "pinned_first_seven_weight":float(w[:7].sum()),
                        "regions_radius_0_to_4":rows}
        assert abs(rows[-1]["pin_induced_deficit_e"])<1e-12
    return {"unfiltered_levels":raw.tolist(),"filtered_one_body_in_V":flat.tolist(),
            "unpinned_two_body_first_12_in_V":empty[:12].tolist(),
            "pinned_two_body_first_12_in_V":levels[:12].tolist(),
            "thermal":result}


def audit(sample,d):
    rank=sample.flux
    number=d["bare_spectral_twist_grid"]
    drift=np.pi/number*(2/sample.nx+2/sample.ny)
    top=-math.inf
    bottom=math.inf
    spectral_max=-math.inf
    for tx in 2*np.pi*np.arange(number)/number:
        for ty in 2*np.pi*np.arange(number)/number:
            e=np.linalg.eigvalsh(sample.hopping(tx,ty))
            top=max(top,float(e[rank-1]))
            bottom=min(bottom,float(e[rank]))
            spectral_max=max(spectral_max,float(e[-1]))
    top+=drift+1e-11
    bottom-=drift+1e-11
    cutoff=sample.center
    effective=sample.filter([top,bottom]).tolist()
    assert spectral_max+drift+1e-11 < cutoff+sample.scale and -4>cutoff-sample.scale
    spectrum={"bare_top_upper":top,"bare_next_lower":bottom,"old_midpoint":cutoff,
              "full_unfiltered_spectral_max_upper":spectral_max+drift+1e-11,
              "fixed_cutoff_rank_certified":bool(top<cutoff<bottom),
              "effective_nth_upper_and_next_lower_V":effective}
    scans={}
    count=3 if rank==6 else 7
    for mesh in [d["many_body_spectral_twist_grid"],13]:
        smallest=math.inf
        broadest=0.
        ratio=math.inf
        witness=None
        for a in range(mesh):
            for b in range(mesh):
                _,_,h=sample.matrices(2*np.pi*a/mesh,2*np.pi*b/mesh)
                ev=np.linalg.eigvalsh(h)
                gap=ev[count]-ev[count-1]
                width=ev[count-1]-ev[0]
                broadest=max(broadest,float(width))
                smallest=min(smallest,float(gap))
                if width>1e-9 and gap/width<ratio-1e-8:
                    ratio=float(gap/width)
                    witness={"turns":[a/mesh,b/mesh],"gap_V":float(gap),"width_V":float(width)}
        scans[str(mesh)]={"minimum_sampled_gap_V":smallest,"maximum_sampled_width_V":broadest,
                          "gap_over_width_worst_example":witness}
    return spectrum,scans


def certify_seven(sample, d, initial):
    """Uniform finite-polynomial gap using the exact magnetic-translation period."""
    mesh=d["seven_state_gap_refinement_per_fundamental_direction"]
    gamma=initial["bare_next_lower"]-initial["bare_top_upper"]
    dh=np.pi/mesh*(2/(3*sample.nx)+2/(6*sample.ny))
    eps=2*dh/gamma
    guard=1.e-10
    i,j=np.triu_indices(7,1)
    r=sample.sh.r[:,None]
    s=sample.sh.s[:,None]
    contact=sample.sh.contact.astype(bool)
    top=-math.inf
    bottom=math.inf
    gap_alpha=math.inf
    for a in range(mesh):
        for b in range(mesh):
            val, v=np.linalg.eigh(sample.hopping(2*np.pi*a/(3*mesh),2*np.pi*b/(6*mesh)))
            top=max(top,val[6])
            bottom=min(bottom,val[7])
            w=(v[r,i]*v[s,j]-v[r,j]*v[s,i])[contact]
            e=np.linalg.eigvalsh(w.conj().T@w)
            low=max(0.,math.sqrt(max(0.,e[7]-guard))-eps)**2
            high=(math.sqrt(max(0.,e[6]+guard))+eps)**2
            gap_alpha=min(gap_alpha,low-high)
    width,next_penalty=sample.filter([top+dh+guard,bottom-dh-guard])
    width += guard
    next_penalty -= guard
    mixing=1/(next_penalty-1-2*width)
    full=gap_alpha-2*width-mixing
    assert full>0
    return {"mesh_per_reduced_period":mesh,"one_body_drift":dh,"uniform_minimum_bare_gap_used":gamma,
            "wedge_displacement_upper":eps,
            "uniform_lowest_seven_filtered_energies_upper_V":width,
            "uniform_higher_filtered_energies_lower_V":next_penalty,
            "uniform_projected_contact_gap_before_dispersion_V":gap_alpha,
            "coupling_schur_correction_V":mixing,"uniform_full_two_electron_gap_lower_V":full,
            "numerical_eigenvalue_guard":guard}


def calculate(d):
    base,pin=read(d["original_sheet"]),read(d["pin_protocol"])
    results={}
    for flux in d["total_flux_quanta"]:
        sample=Sample(flux,base,pin)
        spec,scans=audit(sample,d)
        k=2*np.pi
        positions=d["pin_positions"]
        a=static(sample,0,0,positions[0],d["temperatures_K"],d["radii_torus_l1"])
        b=static(sample,0,0,positions[1],d["temperatures_K"],d["radii_torus_l1"])
        c=static(sample,0,-k*flux/sample.nx,positions[1],d["temperatures_K"],d["radii_torus_l1"])
        worst=max(float(np.max(abs(
            np.roll(a["thermal"][str(t)]["pinned_profile"],1,axis=1)-c["thermal"][str(t)]["pinned_profile"])))
            for t in d["temperatures_K"])
        assert worst<1e-9
        points={}
        for tx,ty in d["point_spectrum_twists"]:
            raw,flat,h=sample.matrices(k*tx,k*ty)
            e=np.linalg.eigvalsh(h)
            points[f"{tx},{ty}"]={"one_body_filtered":flat.tolist(),"two_body":e[:12].tolist()}
        # A ring binary string with two marks and at least two zeros between
        # consecutive marks, including through the periodic boundary.
        pairs=[[i,j] for i in range(flux) for j in range(i+1,flux) if min(j-i,flux-j+i)>=3]
        results[str(flux)]={"cutoff_audit":spec,"two_body_twist_scans":scans,"fixed_spectrum":points,
            "optional_one_in_three_ring_pairs":pairs,"pin_A":a,"pin_B_fixed_global_angles":b,
            "pin_B_matched_loop":c,"matched_translation_max_density_error":worst}
        if flux==7:
            results[str(flux)]["uniform_seven_state_gap"]=certify_seven(sample,d,spec)
    return results


def tidy(x):
    if isinstance(x,dict):return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):return [tidy(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(format(x,".9g")) if abs(x)>1e-12 else 0.
    return x


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if a is None or b is None:return a is b
    return math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-7)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    ans=tidy(calculate(read("inputs.json")))
    if args.check:
        assert close(ans,read("results.json"))
        print("3787 integer flux, fixed filtering and localization checks reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(ans,indent=2)+"\n",encoding="utf8")
