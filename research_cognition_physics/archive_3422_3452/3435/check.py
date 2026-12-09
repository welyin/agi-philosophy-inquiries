"""Shared charge zero mode, finite-wavelength line spectrum and endpoint load."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def line(kidx, length, end):
    phase = lambda k: k*length+sum(math.atan(k*ell) for ell in end)
    lo,hi = 0., kidx*math.pi/length
    for _ in range(55):
        mid = (lo+hi)/2
        if phase(mid)<kidx*math.pi:
            lo=mid
        else:
            hi=mid
    k=(lo+hi)/2
    group_length=length+sum(ell/(1+(k*ell)**2) for ell in end)
    return {"mode":kidx,"k":k,"normalized_recoil_per_energy":1/group_length,
            "squared_voltage_ratio_right_to_left":(1+(k*end[0])**2)/(1+(k*end[1])**2)}


def loaded(a, kappa, g, charge_g, ends, source):
    flat = a*math.sqrt(8/3)
    def sample(length):
        if source=="charge":
            e=charge_g/(length+sum(ends))
            return e,e/(length+sum(ends))
        mode=line(1,length,ends)
        e=g*mode["k"]/math.pi
        return e,e*mode["normalized_recoil_per_energy"]
    lo,hi=flat,a*math.sqrt(3)
    assert sample(hi)[1]<kappa*(hi-flat)
    for _ in range(55):
        mid=(lo+hi)/2
        if sample(mid)[1]>kappa*(mid-flat):
            lo=mid
        else:
            hi=mid
    length=(lo+hi)/2
    en=sample(length)[0]
    spring=.5*kappa*(length-flat)**2
    released=sample(flat)[0]-en-spring
    assert released>0
    return {"length":length,"stored_charge_or_mode_energy":en,"elastic_energy":spring,"released":released,
            "source_input":sample(flat)[0],
            "hinge_deficit":2*math.pi-6*math.asin(a/(2*math.sqrt(a*a-length*length/4)))}


def compute(cfg):
    p=json.loads((HERE/cfg["hinge"]).read_bytes())
    a,g,kap=p["outer_length"],p["quantum_energy_times_length"],p["spring_stiffness"]
    flat=a*math.sqrt(8/3)
    stretch=cfg["scaled_stretch"]
    rows=[]
    for end in cfg["end_lengths"]:
        dc_length=flat+sum(end)
        modes=[line(j,flat,end) for j in cfg["mode_indices"]]
        first=modes[0]["k"]
        if sum(end)>0:
            product=(1+first*sum(end)/math.tan(first*flat))/first**2
            assert abs(product-end[0]*end[1])<1e-13
            # Invert only the unordered pair. Use the two port voltages to label it.
            disc=max(0.,sum(end)**2-4*product)
            recovered=sorted([.5*(sum(end)+math.sqrt(disc)),.5*(sum(end)-math.sqrt(disc))])
        else:
            recovered=[0.,0.]
        assert max(abs(line(5,flat,recovered)["k"]-modes[-1]["k"]),
                   abs(line(2,flat,recovered)["k"]-modes[1]["k"]))<2e-12
        for m in modes:
            j=m["mode"]
            assert abs(line(j,flat*stretch,[x*stretch for x in end])["k"]*stretch-m["k"])<2e-14
            m["pressure_ratio_to_equal_energy_charge"]=m["normalized_recoil_per_energy"]*dc_length
            m["ratio_at_stretch_fixed_pads"]=line(j,flat*stretch,end)["k"]/m["k"]
        err=cfg["relative_end_calibration"]
        interval=[line(5,flat,[x*(1+e) for x in end])["k"] for e in [err,-err]]
        alpha = [ell/dc_length for ell in end]
        def rate_row(mode):
            z = mode["k"]*dc_length
            return [x*x/(1+(z*x)**2) for x in alpha]
        c1,c2 = rate_row(modes[0]),rate_row(modes[1])
        determinant = c1[0]*c2[1]-c1[1]*c2[0]
        if min(end)>0 and end[0]!=end[1]:
            assert determinant!=0
        rows.append({"two_line_rate_constraint_determinant":determinant,"ends":end,"charge_effective_length":dc_length,"DC_pressure_per_energy":1/dc_length,
                     "unordered_ends_inferred_from_DC_and_first_line":recovered,"modes":modes,
                     "heldout_k5_with_end_error":interval,
                     "charged_hinge":loaded(a,kap,g,cfg["charge_energy_times_length"],end,"charge"),
                     "one_photon_hinge":loaded(a,kap,g,cfg["charge_energy_times_length"],end,"photon")})
    assert rows[1]["heldout_k5_with_end_error"][1]<rows[2]["heldout_k5_with_end_error"][0]
    return rows


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=5e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=compute(cfg)
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert near(data,json.loads(path.read_bytes()))
        print("3435 charge scale, distributed modes, held-out lines and equilibrium checked.")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
