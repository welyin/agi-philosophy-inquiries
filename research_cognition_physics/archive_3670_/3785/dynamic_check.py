"""Isolated local-flux drive, branches of the original six-orbital projector."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE/"dynamic_inputs.json").read_text(encoding="utf-8"))
main = json.loads((HERE/cfg["sheet_and_local_seam"]).read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("finite_ramp", HERE.parent/"3784"/"check.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


class LocalDrive:
    def __init__(self):
        self.sheet = prior.old.ChargedSheet(6, 3, main["sheet_sign"])
        self.penalty = 200.0
        self.v_ghz = main["repulsion_h_GHz"]
        s = self.sheet
        self.start = s.h0+s.edge_x+s.edge_x.conj().T+s.edge_y+s.edge_y.conj().T
        self.seam = np.zeros_like(self.start)
        for x in main["x_positive_y_links"]:
            a, b = main["y_link_from"]*6+x, (main["y_link_from"]+1)*6+x
            self.seam[b,a] = self.start[b,a]

    def orbitals(self, angle):
        shift = np.expm1(1j*angle)*self.seam
        return np.linalg.eigh(self.start+shift+shift.conj().T)

    def frames(self, angle, unused_phi):
        _, orbitals = self.orbitals(angle)
        u = orbitals[:,:6]
        one = self.penalty*(np.eye(18)-u@u.conj().T)
        full = self.sheet.pair_hamiltonian(one)
        full[np.diag_indices_from(full)] += self.sheet.contact
        e, v = np.linalg.eigh(full)
        return e[None,:], v[None,:,:]


def windows(sheet):
    def count(sites):
        return np.isin(sheet.r,sites).astype(int)+np.isin(sheet.s,sites).astype(int)
    ops = {}
    for lo, name in ((0,"left"),(3,"right")):
        for rows in (2,3):
            ops[f"{name}_{2*rows}"] = count([6*y+x for y in range(rows) for x in (lo,lo+1)])
    return ops


def preparations(zero):
    entries = {}
    for key in cfg["initial_states"]:
        prob = np.zeros_like(zero)
        if key == "triplet":
            prob[:3] = 1/3
        else:
            exponential = -(zero-zero.min())*(prior.HK*main["repulsion_h_GHz"]*1e9/key)
            prob = np.exp(exponential)
            prob /= prob.sum()
        entries[str(key)] = prob
    return entries


def run_mesh(pump, mesh, sign):
    en, ev = pump.frames(0,0)
    e, v = en[0], ev[0]
    wt = preparations(e)
    # All 153 final states. Only initial sectors whose total probability is
    # below 10^-34 may be omitted. Omitted mass is included in the output.
    low = np.flatnonzero(e < pump.penalty/2)
    assert np.array_equal(low,np.arange(15))
    assert all(w[15:].sum() < 1e-34 for w in wt.values())
    seed = ev[:,:,:15]
    ops = windows(pump.sheet)
    initial = {k: (abs(v)**2)@w for k,w in wt.items()}
    times = cfg["ramp_duration_ns"]
    states = prior.propagate(pump,0.,sign,mesh,times,seed)
    result = {}
    for state, duration in zip(states,times):
        end = v.conj().T@state[0]
        assert np.linalg.norm(end.conj().T@end-np.eye(15)) < 1e-8
        transition = abs(end)**2
        for key, w in wt.items():
            final = transition@w[:15]
            work = (e[:,None]-e[None,:15])*transition
            row = {"work_over_h_MHz": float(np.sum(work*w[:15])*pump.v_ghz*1000),
                   "initial_triplet": float(w[:3].sum()),
                   "final_triplet": float(final[:3].sum()),
                   "final_high": float(final[15:].sum()),
                   "omitted_initial_probability": float(w[15:].sum()), "excess_e": {}}
            for hold in cfg["endpoint_holds_ns"]:
                evolved = v@(np.exp(-2j*np.pi*e*pump.v_ghz*hold)[:,None]*end)
                distribution = (abs(evolved)**2)@w[:15]
                excess = distribution-initial[key]
                assert abs(excess.sum()) < 1e-9
                charges = {location:float(op@excess) for location,op in ops.items()}
                for size in (4,6):
                    # Number in the complementary sites is counted separately.
                    outside = 2-ops[f"left_{size}"]-ops[f"right_{size}"]
                    charges[f"outside_{size}"] = float(outside@excess)
                    assert abs(charges[f"left_{size}"]+charges[f"right_{size}"]+
                               charges[f"outside_{size}"]) < 1e-8
                row["excess_e"][str(hold)] = charges
            assert row["work_over_h_MHz"] >= -1e-6
            result[f"{sign:+d}_{duration}_{key}"] = row
    return result


def max_deltas(latest,old):
    return {
        "charge_e":max(abs(q-old[k]["excess_e"][t][loc])
                       for k,row in latest.items() for t,d in row["excess_e"].items()
                       for loc,q in d.items()),
        "work_over_h_MHz":max(abs(row["work_over_h_MHz"]-old[k]["work_over_h_MHz"])
                               for k,row in latest.items()),
        "final_high":max(abs(row["final_high"]-old[k]["final_high"]) for k,row in latest.items()),
        "final_triplet":max(abs(row["final_triplet"]-old[k]["final_triplet"]) for k,row in latest.items())}


def run():
    pump = LocalDrive()
    gaps = []
    for theta in np.linspace(0,2*np.pi,cfg["mesh_gap_samples"]):
        levels, _ = pump.orbitals(theta)
        gaps.append(levels[6]-levels[5])
    # ||phase seam||=1 for the three disjoint links; ||h'||=1.
    smooth_lower = min(gaps)-2*np.pi/(cfg["mesh_gap_samples"]-1)
    assert smooth_lower>0
    prev = None
    history = {}
    for mesh in cfg["step_counts"]+cfg["refinement_if_needed"]:
        data = {}
        for sign in cfg["seam_turns"]:
            data.update(run_mesh(pump,mesh,sign))
        if prev is not None:
            history[str(mesh)] = max_deltas(data,prev)
        print("grid",mesh,history.get(str(mesh),{}),flush=True)
        if (mesh >= max(cfg["step_counts"]) and
                history[str(mesh)]["charge_e"] < cfg["desired_mesh_difference_e"] and
                history[str(mesh)]["work_over_h_MHz"] < cfg["work_refinement_target_MHz_after_first_charge_convergence"]):
            break
        prev = data
    return {"last_mesh":mesh,"minimum_sampled_one_body_gap":min(gaps),
            "one_body_gap_Lipschitz_lower":smooth_lower,
            "mesh_max_changes":history,"hold_and_ramp":data}


def close(a,b,key=""):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k],k) for k in a)
    return math.isclose(a,b,rel_tol=2e-6,abs_tol=5e-7 if "MHz" in key else 2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"dynamic_results.json"
    if args.check:
        assert close(result,json.loads(path.read_text(encoding="utf-8")))
        print("3785 isolated local flux drive reproduced")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
