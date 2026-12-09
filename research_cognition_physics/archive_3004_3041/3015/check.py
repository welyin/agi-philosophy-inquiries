"""Gauge-closed strips with a shared electric edge and finite local plaquette flips."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


class Strip:
    def __init__(self,sites,limit,electric,magnetic,cancel_shared=False):
        self.sites=sites
        self.config=np.array(list(itertools.product(range(-limit,limit+1),repeat=sites)))
        self.lookup={tuple(c):i for i,c in enumerate(self.config)}
        self.magnetic=magnetic
        change=self.config-np.roll(self.config,1,axis=1)
        self.energy=electric/4*(2*np.sum(self.config**2,axis=1)+np.sum(change**2,axis=1))
        if cancel_shared:
            self.energy+=electric/2*np.sum(self.config*np.roll(self.config,1,axis=1),axis=1)
        self.diagonal=self.energy+sites*magnetic
        self.links=[]
        for site in range(sites):
            left=np.flatnonzero(self.config[:,site]<limit)
            right=[]
            for c in self.config[left]:
                c[site]+=1
                right.append(self.lookup[tuple(c)])
            self.links.append((left,np.array(right)))
        unseen=set(range(len(self.config)))
        self.orbits=[]
        while unseen:
            representative=self.config[min(unseen)]
            indices=np.array([[self.lookup[tuple(sign*np.roll(representative,j))]
                              for j in range(sites)] for sign in (1,-1)])
            self.orbits.append(indices)
            unseen.difference_update(indices.ravel())

    def action(self,states):
        out=self.diagonal[:,None]*states
        for start,end in self.links:
            out[end]-=.5*self.magnetic*states[start]
            out[start]-=.5*self.magnetic*states[end]
        return out

    def sectors(self):
        sectors={}
        dimension=0
        for m,parity in itertools.product(range(self.sites),(1,-1)):
            angles=np.exp(-2j*np.pi*m*np.arange(self.sites)/self.sites)
            weights=np.r_[angles,parity*angles]
            basis=[]
            for indices in self.orbits:
                v=np.zeros(len(self.config),complex)
                np.add.at(v,indices.ravel(),weights)
                if np.linalg.norm(v)>1e-10:
                    basis.append(v/np.linalg.norm(v))
            if basis:
                projection=np.array(basis).T
                h=projection.conj().T@self.action(projection)
                np.testing.assert_allclose(h,h.conj().T,atol=7e-14)
                levels,states=np.linalg.eigh(h)
                vectors=projection@states
                assert np.max(abs(self.action(vectors)-vectors*levels))<3e-12
                sectors[m,parity]=levels,vectors
                dimension+=len(levels)
        assert dimension==len(self.config)
        return sectors


def inspect_strip(sites,limit,e,b,times,kick,do_rival=False):
    strip=Strip(sites,limit,e,b,do_rival)
    sectors=strip.sectors()
    base,states=sectors[0,1]
    ground=states[:,0]
    ground_energy=base[0]
    assert abs(ground_energy-min(v[0][0] for v in sectors.values()))<1e-12
    bands=[]
    for m in range(sites//2+1):
        k=2*np.pi*m/sites
        obs=strip.config@np.exp(-1j*k*np.arange(sites))/np.sqrt(sites)
        levels,odd=sectors[m,-1]
        overlap=abs(odd.conj().T@(obs*ground))**2
        np.testing.assert_allclose(np.sum(overlap),np.sum(abs(obs*ground)**2),atol=5e-12)
        mask=abs(levels-levels[0])<1e-9
        bands.append({"momentum_label":m,"gap":float(levels[0]-ground_energy),
                      "lowest_line_weight":float(np.sum(overlap[mask])),
                      "lowest_fraction_of_integrated_weight":float(np.sum(overlap[mask])/np.sum(overlap))})
    excited=np.exp(1j*kick*strip.config[:,0])*ground
    delta=float(np.vdot(excited,strip.action(excited[:,None])[:,0]).real-ground_energy)
    start,end=strip.links[0]
    local_magnetic=np.vdot(ground[end],ground[start]).real
    np.testing.assert_allclose(delta,b*(1-np.cos(kick))*local_magnetic,atol=4e-12)
    expansions=[(levels,vec,vec.conj().T@excited) for levels,vec in sectors.values()]
    readings={}
    for time in times:
        wave=sum(vec@(np.exp(-1j*(levels-ground_energy)*time)*amps)
                 for levels,vec,amps in expansions)
        flux=abs(wave)**2@strip.config
        assert abs(np.vdot(wave,wave)-1)<3e-12
        np.testing.assert_allclose(flux[1:],flux[:0:-1],atol=2e-12)
        readings[f"{time:.8g}"]=flux[:sites//2+1].tolist()
    return {"ground_energy":float(ground_energy),"bands":bands,"kick_energy":delta,"flux_after_local_kick":readings}


def calculate(cfg):
    e,b,s=cfg["electric"],cfg["magnetic"],cfg["scale"]
    old=json.loads((HERE/cfg["single_plaquette_calibration"]).read_bytes())
    assert (e,b,s)==(old["electric_coefficient"],old["magnetic_coefficient"],old["scale"])
    times=cfg["physical_time_windows"]
    windows=[0.,*times,times[-1]/s]
    data={}
    for sites in cfg["site_counts"]:
        row=inspect_strip(sites,cfg["plaquette_flux_limit"],e,b,windows,cfg["kick"])
        actual=inspect_strip(sites,1,e/s,b/s,[times[-1],s*times[-1]],cfg["kick"])
        np.testing.assert_allclose(actual["kick_energy"],row["kick_energy"]/s,atol=4e-12)
        np.testing.assert_allclose(actual["bands"][0]["gap"],row["bands"][0]["gap"]/s,atol=4e-12)
        for physical, base_time in ((times[-1],times[-1]/s),(s*times[-1],times[-1])):
            np.testing.assert_allclose(actual["flux_after_local_kick"][f"{physical:.8g}"],
                                       row["flux_after_local_kick"][f"{base_time:.8g}"],atol=4e-12)
        row["isotropic_scale_holdout"]={
            "gap_at_zero_momentum":row["bands"][0]["gap"]/s,
            "force_excited_minus_ground_at_zero_momentum":row["bands"][0]["gap"]/s**2,
            "kick_energy":row["kick_energy"]/s,
            "force_kicked_minus_ground":row["kick_energy"]/s**2,
            "flux_at_original_physical_time":row["flux_after_local_kick"][f"{times[-1]/s:.8g}"],
            "flux_after_scaled_hold_time":row["flux_after_local_kick"][f"{times[-1]:.8g}"],
            "scaled_hold_time":s*times[-1]}
        data[str(sites)]=row
    rival=inspect_strip(4,1,e,b,times,cfg["kick"],True)
    for vals in rival["flux_after_local_kick"].values():
        np.testing.assert_allclose(vals[1:],0.,atol=5e-12)
    weak={}
    for ratio in cfg["weak_b_over_e"]:
        row=inspect_strip(4,1,e,e*ratio,[],cfg["kick"])
        bandwidth=row["bands"][-1]["gap"]-row["bands"][0]["gap"]
        weak[str(ratio)]={"bandwidth":bandwidth,"ratio_to_second_order":bandwidth/(4*e*ratio**2/3)}
    stress=cfg["cutoff_stress_test"]
    higher=inspect_strip(stress["sites"],stress["plaquette_flux_limit"],e,b,[times[-1]],cfg["kick"])
    seven=cfg["original_seven_level_test"]
    assert seven["plaquette_flux_limit"]==old["max_flux_number"]
    original=inspect_strip(seven["sites"],seven["plaquette_flux_limit"],e,b,[times[-1]],cfg["kick"])
    err=cfg["optional_total_one_point_read_error"]
    longest_time=s*max(times)
    halfwidth=(2*err["preparation_trace_distance"]+2*err["kick_angle"]
               +2*longest_time*err["hamiltonian_operator_norm"]+b*err["time_halfwidth"]
               +err["measurement_and_sampling"])
    cap=seven["plaquette_flux_limit"]
    original["conditional_readout_halfwidth_at_last_time"]=(
        2*cap*(err["preparation_trace_distance"]+cap*err["kick_angle"]
               +times[-1]*err["hamiltonian_operator_norm"])
        +b*err["time_halfwidth"]+err["measurement_and_sampling"])
    return {"hard_flux_one":data,"single_calibration_competitor_N4":rival,
            "hard_flux_two_N4_stress":higher,"original_seven_level_N4":original,
            "small_B_bandwidth_N4":weak,
            "bounded_flux_individual_readout_halfwidth":halfwidth}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:
            compare(x[key],y[key])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        assert len(x)==len(y)
        for a,b in zip(x,y,strict=True):
            compare(a,b)
    else:
        np.testing.assert_allclose(x,y,atol=3e-10,rtol=3e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"results.json"
    if args.write:
        with target.open("w",encoding="utf-8") as fp:
            json.dump(data,fp,indent=2,allow_nan=False)
            fp.write("\n")
    else:
        compare(data,json.loads(target.read_bytes()))
        print("3015: flux-conserving strips, momentum spectra, unitary local pulse, work and controls verified")
