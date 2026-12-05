"""Rerun the physical gauge thresholds and Wilson evolution after adding the transfer portal."""
import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def compute():
    cfg = read("inputs.json")
    spec = read(cfg["preceding_test"])
    src = HERE/cfg["threshold_archive"]
    old = read(src/"results.json")
    api = runpy.run_path(str(src/"check.py"))
    base = read(cfg["baseline"])["shared_witness"]
    ew, strong = read(cfg["electroweak"]), read(cfg["strong"])
    start = ew["mu_ref_GeV"]
    inv = 4*math.pi/np.square([ew[k][0] for k in ("g1_GUT","g2","g3")])
    ordinary = inv[2]
    inv[2] = 1/strong["strong_lattice_5f"]["ALPHA_2026"][0]
    inv[2] += math.log(strong["top_MS_matching_GeV"][0]/start)/(3*math.pi)
    poles0 = api["split"](base, inv[2]-ordinary, 1.e13)
    vector = np.array([.4,0.,1.])
    a,b = old["marked_single_X_electron"][cfg["flavor"]]["electron_duql_and_qque_modulus"]
    mp,mpi,me = spec["proton_neutral_pion_electron_GeV"]
    w0,w1 = [x[0] for x in spec["mixed_W0_W1_abs_with_component_errors_GeV2"]]
    s0,s1 = [x[0] for x in spec["all_left_W0_W1_abs_with_component_errors_GeV2"]]
    E = (mp**2+me**2-mpi**2)/(2*mp)
    unit = spec["year_s"]/spec["hbar_GeV_s"]
    kin = spec["search_lower_year"]*unit*E*math.sqrt(E**2-me**2)/(16*math.pi*mp)
    rho, mu = me/E, me/mp
    y, overlap = cfg["scalar_yukawa"],cfg["local_overlap_GeV"]
    old_gate = read("../../archive_2803_2823/2819/inputs.json")
    th = math.pi*math.sqrt(2*old_gate["half_cycles"]-1)/math.sqrt(2)
    gate_time = th/(overlap*y)
    rows = {}
    for field,k in (("complex_scalar",1/6),("vectorlike_triplet_spectrum",1.)):
        rows[field] = {}
        for r in cfg["radii"]:
            cases = {}
            for f in cfg["pole_fraction_of_heavy_vector"]:
                active = max(-math.log(f),0.)
                u = poles0["U"]*math.exp(k*active/43)
                sextet = poles0["S"]*math.exp(8*k*active/43)
                mx = r*u
                mc = f*mx
                events = api["baseline_events"](base)
                for mass,db in ((1.e13,api["T"]),(sextet,api["S"]),(u,api["Z"]),
                                (u,api["H"]),(u/r**2,api["ADJ"]),(mc,k*vector)):
                    events.append((mass,db,np.zeros(3)))
                end,gainL,gainR,minimum = api["integrate"](start,inv,base["soft_GeV"],events,mx)
                assert np.ptp(end)<1.e-6 and minimum>5 and sextet<u
                gx = math.sqrt(4*math.pi/np.mean(end))
                A1,A2 = 1.25*gainL,1.25*gainR
                cl,cr = (gx/mx)**2*A1*a,(gx/mx)**2*A2*b
                gauge_norm = math.hypot(cl,cr)
                c = cfg["scalar_Wilson_gain"]*y*y/mc**2
                shape = c*math.sqrt(kin*(1+rho))*math.hypot(s0,mu*s1)
                lower = (max(0., math.sqrt(kin*(1-rho))*gauge_norm*(w0-mu*w1)-shape))**2
                upper = (math.sqrt(kin*(1+rho))*gauge_norm*(w0+mu*w1)+shape)**2
                tilt = mu*s1/s0
                residue = max(0., cr*w0-cl*mu*w1-tilt*(cl*w0+cr*mu*w1))
                floor = kin*(1-rho)*residue**2/(1+tilt**2)
                contact = mx/gx/math.sqrt(A1)
                nupper = {}
                for name,scale in old["minimum_contact_scale_GeV_by_error"][0].items():
                    # m_N/(32pi) < 1/(32pi) GeV. Norm includes flavor, QCD and Clebsches.
                    extra = c*cfg["neutral_channel_norm_bound_GeV2"]
                    extra *= math.sqrt(cfg["neutral_searches_years"][name]*unit/(32*math.pi))
                    nupper[name] = ((scale/contact)**2+extra)**2
                loss = old_gate["slots"]*gate_time*cfg["max_width_in_single_mode_units"]*y*y*mc/(16*math.pi)
                cases[str(f)]=dict(U=u, M6=sextet, MX=mx, Mc=mc, inv_gauge=end.tolist(),
                                   gauge_running=[A1,A2], electron_rate=[lower,upper],
                                   unavoidable_electron_floor=floor, neutral_rates_upper=nupper,
                                   four_slot_extra_error=loss, Wilson_GeV_minus2=c)
            assert np.allclose(cases["1.0"]["inv_gauge"],cases["2.0"]["inv_gauge"],rtol=0,atol=1e-12)
            rows[field][str(r)] = cases
    assert 373 < rows["complex_scalar"]["1.0"]["1.0"]["unavoidable_electron_floor"] < 374
    assert .615 < rows["complex_scalar"]["6.5"]["1.0"]["electron_rate"][1] < .617
    selected = {}
    for field in rows:
        for r,land in rows[field].items():
            for f,candidate in land.items():
                if (land["1.0"]["electron_rate"][0]>1 and candidate["electron_rate"][1]<1
                        and max(candidate["neutral_rates_upper"].values())<1):
                    selected.setdefault(field,[]).append([r,f])
    assert len(selected)==2
    exit_f={name:(poles0["S"]/poles0["U"])**(43/(7*k))
            for name,k in (("complex_scalar",1/6),("vectorlike_triplet_spectrum",1))}
    return dict(baseline=poles0, fraction_at_M6_equals_U_formal=exit_f,
                transfer_seconds=gate_time*spec["hbar_GeV_s"], new_five_channel_windows=selected,
                threshold_rows=rows)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=2.e-11,abs_tol=1.e-90)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=compute()
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as stream:
            stream.write(json.dumps(out,indent=2)+"\n")
    if args.check or not args.write:
        assert same(out,read("results.json"))
    print(out["new_five_channel_windows"])
    for field,r in (("complex_scalar","5.5"),("vectorlike_triplet_spectrum","5.0")):
        for f in ("1.0","0.0001","1e-06"):
            case=out["threshold_rows"][field][r][f]
            print(field,r,f,case)
