"""Use the full original dimer charge operator, independently calibrated geometry and Gibbs trace."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def load_material(config):
    path = (HERE/config["original_operator"]).resolve()
    spec = importlib.util.spec_from_file_location("material967", path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    _, sample, charge, _, _, _, _, _, _ = lib.load()
    bare, cross = lib.operators(3, sample["H"], charge)
    return sample["H"], charge, bare, cross


def geometry(profile, r, z):
    d = profile["dipole_endpoint_separation_d"]
    strength = profile["coulomb_energy_length_C"]
    terms = [(2,z),(-1,z+d),(-1,z-d)]
    value = strength*sum(sign/math.hypot(r,b) for sign,b in terms)
    slope = -strength*r*sum(sign/math.hypot(r,b)**3 for sign,b in terms)
    return value, slope


def gibbs(hamiltonian, temperature, observable):
    energy, basis = np.linalg.eigh(hamiltonian)
    relative = -(energy-energy[0])/temperature
    weights = np.exp(relative)
    free = energy[0]-temperature*math.log(sum(weights))
    weights /= sum(weights)
    mean = weights@energy
    obs = np.einsum("ij,ij->j", basis,observable@basis)
    return {"free":float(free),"mean_energy":float(mean),"entropy":float((mean-free)/temperature),
            "mean_observable":float(weights@obs)}


def cycle(station,radius,x0,cfg,third):
    hot, cold = cfg["hot"],cfg["cold"]
    dx = cfg["isothermal_half_step"]
    points = [station(radius,x0-dx,hot,third),station(radius,x0+dx,hot,third),
              station(radius,x0+dx,cold,third),station(radius,x0-dx,cold,third)]
    work, heat = [], []
    for i, p in enumerate(points):
        q = points[(i+1)%4]
        if i%2==0:
            work.append(p["free"]-q["free"])
            heat.append((hot if i==0 else cold)*(q["entropy"]-p["entropy"]))
        else:
            work.append(0.)
            heat.append(q["mean_energy"]-p["mean_energy"])
    assert abs(sum(heat)-sum(work))<1e-13
    return {"each_stroke_work_out":work,"each_stroke_heat_in":heat,"net_work_out":sum(work)}


def calculate(cfg):
    profile = read(cfg["charge_fixture"])
    previous = read(cfg["clearance"])
    x0, z = previous["zero_spacing"],profile["longitudinal_center_offset_z"]
    onsite, charge, bare, bonds = load_material(cfg)
    edge = bonds[0,1]
    two_arms = bonds[0,2]+bonds[1,2]
    def station(radius,x,temp,third=True):
        direct, slope = geometry(profile,x,z)
        arm = geometry(profile,radius,z/2)[0] if third else 0.
        eq = gibbs(bare+direct*edge+arm*two_arms,temp,edge)
        eq["force_x"] = -slope*eq["mean_observable"]
        arm_factor = math.sqrt(radius**2-(x/2)**2)
        eq["torque"] = eq["force_x"]*arm_factor
        return eq
    output = {}
    for r in cfg["radii"]:
        arm = geometry(profile,r,z/2)[0]
        rows = {}
        for temp in cfg["temperatures"]:
            state = station(r,x0,temp)
            spectator = station(r,x0,temp,False)
            assert abs(spectator["mean_observable"])<3e-13
            leaf = gibbs(onsite+arm*charge,temp,charge)
            log_weight = (-1-2*leaf["free"]+state["free"])/temp
            lower = 2*math.exp(log_weight)*leaf["mean_observable"]**2
            amount = state["mean_observable"]
            assert amount+1e-14>=lower>0
            angular_slope = previous["slope_at_zero"]*math.sqrt(r*r-x0*x0/4)
            preparation = cfg["thermal_generator_error_mod_identity"]+cfg["preparation_trace_distance"]
            halfwidth = (2*angular_slope*preparation+cfg["angle_derivative_operator_error"]
                         +cfg["each_mean_torque_read_error"])
            rows[str(temp)] = {"connected_torque":state["torque"]-spectator["torque"],
                               "connected_torque_error_two_runs":2*halfwidth,
                               "charge_correlation":amount,"positive_path_lower_bound":lower,
                               "force_chord":state["force_x"]}
        coupled = cycle(station,r,x0,cfg,True)
        reference = cycle(station,r,x0,cfg,False)
        output[str(r)]={"arm_interaction":arm,"thermal_results":rows,"engine":coupled,
                        "uncoupled_engine":reference,
                        "difference_in_cycle_work":coupled["net_work_out"]-reference["net_work_out"]}
    return output


def compare(actual, saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for key in actual:
            compare(actual[key],saved[key])
    else:
        np.testing.assert_allclose(actual,saved,rtol=1e-8,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write",action="store_true")
    flags.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    values=calculate(read("inputs.json"))
    path=HERE/"results.json"
    if opts.write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        compare(values,json.loads(path.read_bytes()))
        print("2974 full native dimer trace, positive-history certificate and heat/work cycle checked.")
