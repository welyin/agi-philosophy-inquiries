import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sheet_3782", HERE/"../3782/check.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

class LocalFlux:
    def __init__(self, cfg, old):
        self.sheet = prior.ChargedSheet(*old["size"],cfg["sheet_sign"])
        s = self.sheet
        self.base = s.h0 + s.edge_x + s.edge_y + (s.edge_x+s.edge_y).conj().T
        self.links = [(x+6*cfg["y_link_from"], x+6*(cfg["y_link_from"]+1))
                      for x in cfg["x_positive_y_links"]]
        self.degree = old["majority_polynomial_degree"]
        self.radius = old["single_particle_spectral_radius_about_midgap"]
        self.penalty = old["high_band_cost_V"]
        self.k = np.arange(self.degree//2+1, self.degree+1)
        self.log_coeff = np.array([math.lgamma(self.degree+1)-math.lgamma(j+1)
                                   -math.lgamma(self.degree-j+1) for j in self.k])
        self.windows = {}
        for label, (x,y) in zip(("L", "R"),cfg["core_faces_lower_left"]):
            core = [6*y+x,6*y+x+1,6*(y+1)+x,6*(y+1)+x+1]
            extended = core+[6*((y+2)%3)+x,6*((y+2)%3)+x+1]
            self.windows[label+"4"] = self.count(core)
            self.windows[label+"6"] = self.count(extended)
        self.incidence = (s.r[:,None]==np.arange(18)).astype(int) + (s.s[:,None]==np.arange(18))

    def count(self, region):
        return np.isin(self.sheet.r,region).astype(int)+np.isin(self.sheet.s,region)

    def orbitals(self, turns):
        hopping = self.base.copy()
        for a,b in self.links:
            hopping[b,a] *= np.exp(2j*np.pi*turns)
            hopping[a,b] = hopping[b,a].conjugate()
        return np.linalg.eigh(hopping)

    def high_weight(self, energies):
        # Evaluate the upper majority tail at p<=1/2; reflect for the other side.
        p = .5*(1+(energies+(1+math.sqrt(3))/2)/self.radius)
        assert min(p)>0 and max(p)<1
        a = np.minimum(p,1-p)[:,None]
        tails = np.exp(self.log_coeff + self.k*np.log(a)
                       + (self.degree-self.k)*np.log1p(-a)).sum(axis=1)
        return np.where(p<=.5,tails,1-tails)

    def system(self, turns, rule, onsite=0.):
        e,u = self.orbitals(turns)
        w = np.arange(len(e))>=6 if rule=="rank6" else self.high_weight(e)
        h = self.sheet.pair_hamiltonian(self.penalty*(u*w)@u.conj().T)
        diagonal = self.sheet.contact + onsite*(1-np.cos(2*np.pi*turns))*(self.windows["L4"]+self.windows["R4"])
        h[np.diag_indices(len(h))] += diagonal
        return h, w

def weights(e, v_kelvin, temp):
    p = np.exp(-(e-e.min())*v_kelvin/temp)
    return p/p.sum()

def static_scan(sheet,cfg,v_kelvin):
    rows={}
    for rule, local in (("rank6",0.),("majority",0.),("rank6",cfg["alternative_local_response_over_V"])):
        case={}
        for f in cfg["turns"]:
            h, high_weights = sheet.system(f,rule,local)
            e,u=np.linalg.eigh(h)
            at_f={}
            for T in cfg["temperatures_K"]:
                prob=(abs(u)**2)@weights(e,v_kelvin,T)
                density=prob@sheet.incidence
                assert abs(density.sum()-2)<1e-10
                ref=2/18
                obs={k:float(prob@v-int(k[1])*ref) for k,v in sheet.windows.items()}
                obs["outside_two_cores"]=-obs["L4"]-obs["R4"]
                at_f[str(T)]=obs
            case[str(f)]={"mean_excess_e":at_f,"sixth_orbital_cost_V":float(sheet.penalty*high_weights[5])}
        rows[f"{rule}_local{local:g}"]=case
    return rows

def release(sheet,cfg,v_kelvin):
    h,_=sheet.system(0.,"rank6")
    e,u=np.linalg.eigh(h)
    low=e<100
    assert sum(low)==15
    zero=u[:,:3]
    weights_by_T={T:weights(e,v_kelvin,T) for T in cfg["temperatures_K"]}
    regions={}
    for size in (4,6):
        obs=sheet.windows["L"+str(size)]-sheet.windows["R"+str(size)]
        a=u[:,low].conj().T@(obs[:,None]*u[:,low])
        assert np.linalg.norm(zero.conj().T@(obs[:,None]*zero))<1e-9
        energies=e[low]
        budget=cfg["max_energy_above_ground_V"]
        high_p=budget/(min(e[~low])-e[0])
        split=min(e[~low])-max(energies)
        dest={}
        for duration in cfg["unforced_observation_ns"]:
            # Removing diagonal phases leaves a Hermitian sinc Schur product.
            averaged=a*np.sinc((energies[:,None]-energies)*cfg["repulsion_h_GHz"]*duration)
            low_norm=max(abs(np.linalg.eigvalsh(averaged)))
            cross_bound=2*np.max(abs(obs))/(2*np.pi*cfg["repulsion_h_GHz"]*duration*split)
            all_bound=low_norm+2*np.sqrt(high_p)*cross_bound+high_p*max(abs(obs))
            dest[str(duration)]={"low_band_bound_e":low_norm,"energy_meter_bound_e":all_bound}
        # Sorted-spectrum trace inequality, no assumption about the path of the drive.
        lmin={}
        threshold=2/3-2*cfg["readout_abs_halfwidth_e"]
        for T,w in weights_by_T.items():
            eta=cfg["fixed_work_multipliers_V"][str(T)]
            ordered=np.linalg.eigvalsh(h-np.diag(eta*obs))
            lower=eta*threshold+w@(ordered-e)
            lmin[str(T)]={"dual_slope_V":eta,"work_lower_for_dipole_V":lower}
        regions[str(size)]={"duration":dest,"work":lmin,"max_high_probability":high_p}
    return regions

def compute(cfg):
    old=read((HERE/cfg["prior"]).resolve())
    assert cfg["repulsion_h_GHz"]==old["interaction_over_h_GHz"]
    v_kelvin=6.62607015e-34/1.380649e-23*cfg["repulsion_h_GHz"]*1e9
    sheet=LocalFlux(cfg,old)
    count=cfg["single_particle_gap_grid"]
    gaps=[]
    for f in np.arange(count)/count:
        e,_=sheet.orbitals(f)
        gaps.append(e[6]-e[5])
    return {"static":static_scan(sheet,cfg,v_kelvin),"release":release(sheet,cfg,v_kelvin),
            "orbital_minimum_sampled":min(gaps),
            "orbital_minimum_continuous_lower":min(gaps)-2*np.pi/count,
            "v_K":v_kelvin,"hardware_delivered":False}

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(float,np.floating)):
        return 0. if abs(x)<1e-10 else float(format(x,'.8g'))
    return x

def agrees(calculated, saved):
    if isinstance(calculated, dict):
        return calculated.keys() == saved.keys() and all(
            agrees(value, saved[key]) for key, value in calculated.items()
        )
    if isinstance(calculated, float):
        # Stored values have eight significant digits. LAPACK may round the last digit differently.
        return np.isclose(calculated, saved, rtol=1e-7, atol=1e-12)
    return calculated == saved


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    options=ap.parse_args()
    out=clean(compute(read(HERE/"inputs.json")))
    path=HERE/"results.json"
    if options.check:
        assert agrees(out, read(path))
        print("3785 local flux dipole, finite-band ambiguity, release and work bounds verified")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
