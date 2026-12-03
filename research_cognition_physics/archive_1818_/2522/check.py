"""Three prepared batches, a returning mechanical mode, and a neutral paired read."""
from pathlib import Path
import argparse
import json
import hashlib
from itertools import product
import numpy as np

HERE=Path(__file__).resolve().parent


def aggregate_source(ds, first, last):
    words=[list(w) for w in product(range(3),repeat=4)]
    raw=np.array([np.prod([(1/d)**k/(1+1/d+1/d**2) for d,k in zip(ds,w)]) for w in words])
    i,j=words.index(first),words.index(last)
    z=(raw[i]-raw[j])/2
    pop=raw.copy()
    pop[i]=pop[j]=(raw[i]+raw[j])/2
    pairs=[]
    for flags in product(range(2),repeat=4):
        a=[(first[k],last[k])[b] for k,b in enumerate(flags)]
        b=[(last[k],first[k])[v] for k,v in enumerate(flags)]
        pairs.append((np.array(a),np.array(b),pop[words.index(a)]*pop[words.index(b)]))
    q=sum(r[2] for r in pairs)
    return pop[i],q,2*z*z/q,pairs


def compute_echo(a,b,c,s,thermal,rho_ann):
    def D(z):
        evals,vs=np.linalg.eigh(-1j*(z*rho_ann.conj().T-z.conjugate()*rho_ann))
        return (vs*np.exp(1j*evals))@vs.conj().T
    wi=D(-c)@D(s*b)@D(a)
    wf=D(c)@D(s*b)@D(-a)
    return np.trace((wi*thermal)@wf.conj().T)


def finite_transfer(cfg, p, q, base):
    a=cfg["kick"]
    b=a*np.exp(1j*np.pi*cfg["middle_angle_over_pi"])
    n=cfg["fock_levels"]
    oc=cfg["mean_occupation"]
    ann=np.diag(np.sqrt(np.arange(1,n)),1)
    thermal=(oc/(1+oc))**np.arange(n)
    thermal/=thermal.sum()
    rows=[]
    for error in cfg["late_phase_errors"]:
        c=a*np.exp(1j*error)
        visibility=np.exp(-2*(2*oc+1)*abs(a-c)**2)
        phi=4*np.imag(b*np.conj(c))
        for s in (-1,1):
            val=visibility*np.exp(1j*s*phi)
            direct=compute_echo(a,b,c,s,thermal,ann)
            assert abs(val-direct)<1e-10
            rows.append({"late_phase_error":error,"middle_sign":s,"echo_visibility":visibility,
                         "phase_rad":s*phi,"conditional_quadratures":[base*val.real,base*val.imag],
                         "raw_quadratures_per_launched_triple":[p*q*base*val.real,p*q*base*val.imag],
                         "fock_matches_weyl":True})
    return rows


def geometry(cfg, first,last,pairs):
    g=cfg["weak_field_example"]
    a,b=g["side_x_m"],g["side_y_m"]
    xx=np.array([-a/2,a/2,-a/2,a/2])
    yy=np.array([b/2,b/2,-b/2,-b/2])
    dn=np.array(last)-np.array(first)
    assert abs(dn@xx)+abs(dn@yy)+abs(dn.sum()) < 1e-13
    np.testing.assert_allclose(dn@(xx*yy),a*b)
    gap=g["gap_J"]/g["c"]**2
    xs=g["probe_positions_m"]
    slopes=[g["G"]*gap*yy/((x-xx)**2+yy**2)**1.5 for x in xs]
    mass=g["reduced_probe_mass_kg"]
    force=mass*(slopes[0]-slopes[1])
    df=force@dn
    midpoint=force@(np.array(first)+last)/2
    def signature(arr):
        return (force@arr-midpoint)/(-df/2)
    for aa,bb,_ in pairs:
        assert abs(signature(aa)+signature(bb))<1e-12
    w=g["omega_per_s"]
    x0=np.sqrt(g["hbar"]/(2*mass*w))
    alpha=x0/g["hbar"]*df/2*2*np.sin(w*g["dwell_s"]/2)/w
    return {"delta_energy_weight_xy_kg_m2":a*b*gap,"delta_generalized_force_N":df,
            "alpha_gravity_example":alpha,"max_differential_phase_rad":8*alpha*alpha,
            "zero_point_length_m":x0}


def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [clean(v) for v in obj]
    if isinstance(obj,(np.floating,float)):
        return float(format(obj,".10g"))
    return obj


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE/cfg["source"]).read_bytes())
    assert json.loads((HERE/cfg["accepted_source"]).read_bytes())["cases"]
    i,f=old["initial"],old["flipped"]
    ds=old["fugacity_denominators"][cfg["fugacity_case"]]
    p,q,base,pairs=aggregate_source(ds,i,f)
    reversed_ds=[ds[1],ds[0],ds[3],ds[2]]
    pr,qr,cr,_=aggregate_source(reversed_ds,i,f)
    g=ds[1]*ds[2]/(ds[0]*ds[3])
    np.testing.assert_allclose([pr/p,qr/q,cr/base],[g,g*g,1.])
    data=clean({"round":2522,"one_middle_word":p,"outer_pair_accept":q,
                "each_middle_given_and_outer_pair_per_triple":p*q,
                "outer_contrast_before_three_kicks":base,
                "thermal_reference_rearrangement":{"fugacity_denominators":reversed_ds,
                    "each_selected_triple_per_launch":pr*qr,"rate_multiplier":pr*qr/(p*q),
                    "phase_fisher_per_triple_at_zero_using_quadrature":2*pr*qr*cr**2},
                "single_signed_kick_phonons":cfg["kick"]**2,
                "source_field_echo":finite_transfer(cfg,p,q,base),
                "newtonian_energy_only_scenario":geometry(cfg,i,f,pairs)})
    out=HERE/"results.json"
    payload=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    if check:
        assert json.loads(out.read_bytes())==data
    else:
        out.write_bytes(payload)
    print("2522 main",hashlib.sha256(payload).hexdigest()[:12])
