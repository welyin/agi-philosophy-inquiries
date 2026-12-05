"""Evolve a finite homogeneous Einstein--collisionless-matter test using the old measured recoil."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Cell:
    def __init__(self, cfg, trial, fraction):
        self.cfg = cfg
        self.fractions = np.array([1-fraction, fraction, 0.])
        gamma = 1/math.sqrt(1-trial["com_beta"]**2)
        legs = [trial["cargo_out_Y_E_cpx_cpy"], trial["target_out_Y_E_cpx_cpy"]]
        self.q = abs(legs[0][2])
        self.rest_sq = np.array([(k[0]/gamma)**2 - self.q**2 for k in legs])
        self.k = cfg["calibrated_kappa_in_field_units"] / cfg["c0"]
        self.lam = cfg["cosmological_term"]

    def material(self, logs):
        volume = math.exp(sum(logs))
        momenta = self.q*np.exp(-logs)
        density = self.cfg["initial_pairs_per_unit_volume"]/volume
        energies = np.sqrt(self.rest_sq[:,None] + momenta[None,:]**2)
        rho = self.cfg["extra_comoving_rest_energy_density_at_initial_cut"]/volume
        rho += density*np.dot(self.fractions, energies.sum(axis=0))
        pressure = density*self.fractions*momenta**2*(1/energies).sum(axis=0)
        return rho,pressure

    def rates(self, state):
        rho,p = self.material(state[:3])
        h = state[3:6]
        dh = self.k*((rho-sum(p))/2 + p) + self.lam - sum(h)*h
        return np.r_[h,dh,np.exp(-state[:3])]

    def step(self, state, dt):
        f = self.rates
        a = f(state)
        b = f(state+dt*a/2)
        c = f(state+dt*b/2)
        d = f(state+dt*c)
        return state + dt*(a+2*b+2*c+d)/6

    def read(self, count):
        rho0,_ = self.material(np.zeros(3))
        state = np.r_[np.zeros(3),np.full(3,math.sqrt((self.k*rho0+self.lam)/3)),np.zeros(3)]
        dt = self.cfg["clock_length_window"]/count
        distance = self.cfg["receiver_comoving_distance"]
        arrivals = [None,None,None]
        defect = 0.
        for i in range(count):
            following = self.step(state,dt)
            rho,_ = self.material(following[:3])
            x,y,z = following[3:6]
            defect=max(defect,abs(x*y+x*z+y*z-self.k*rho-self.lam))
            for j in range(3):
                if arrivals[j] is not None or following[6+j] < distance:
                    continue
                lo,hi = 0.,dt
                for _ in range(36):
                    mid=(lo+hi)/2
                    if self.step(state,mid)[6+j] < distance:
                        lo=mid
                    else:
                        hi=mid
                event=self.step(state,(lo+hi)/2)
                arrivals[j]=[(i*dt+(lo+hi)/2)/self.cfg["c0"],math.expm1(event[j])]
            state=following
        assert all(e is not None for e in arrivals) and defect < 1e-12
        return np.array(arrivals)


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old=json.loads((HERE/cfg["release"]).read_text(encoding="utf8"))
    datum=next(v for v in old["trials"] if v["trial"]==cfg["input_trial"])
    rows=[]
    for p in cfg["programs_y"]:
        cell=Cell(cfg,datum,p)
        coarse=cell.read(cfg["coarse_steps"])
        fine=cell.read(2*cfg["coarse_steps"])
        assert np.max(abs(coarse-fine)) < 5e-10
        dt,dz=fine[1]-fine[0]
        if p == 0.5:
            assert max(abs(dt), abs(dz)) < 1e-11
        else:
            assert min(dt, dz) > 0
        rows.append({"p_y":p,"xyz_arrival_time_and_redshift":fine.tolist(),
                     "y_minus_x_arrival":float(dt),"y_minus_x_redshift":float(dz)})
    return {"round":2797,"finite_cell_members":cfg["torus_side_at_initial_cut"]**3*cfg["initial_pairs_per_unit_volume"],
            "conditional_continuum_predictions":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    data=run()
    path=HERE/"results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        saved=json.loads(path.read_text(encoding="utf8"))
        assert data["finite_cell_members"]==saved["finite_cell_members"]
        for x,y in zip(saved["conditional_continuum_predictions"],data["conditional_continuum_predictions"],strict=True):
            for k,v in x.items():
                np.testing.assert_allclose(v,y[k],atol=1e-11,rtol=1e-9)
    print("2797: two timesteps, three source policies and distinct physical arrival events")
