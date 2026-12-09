"""Static electric, magnetic and mechanical response of a four-charge Hubbard plaquette."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
old_ring = runpy.run_path(str(HERE/CFG["ring_basis"]))
basis, _ = old_ring["ring"](2,2,1,0,0,0)
index = {state:j for j,state in enumerate(basis)}
dim = len(basis)
links = np.zeros((4, dim, dim), complex)
charges = np.array([[sum((bits>>i)&1 for bits in state) for i in range(4)] for state in basis])
doublons = np.array([old_ring["doublons"](s) for s in basis])
for a, state in enumerate(basis):
    for spin,bits in enumerate(state):
        for i in range(4):
            j = (i+1)%4
            if ((bits>>i)&1) and not ((bits>>j)&1):
                dst = list(state)
                dst[spin] ^= (1<<i)|(1<<j)
                links[i,index[tuple(dst)],a] = -(1 if j else (-1)**(bits.bit_count()-1))

quintet = np.array([old_ring["site_order_sign"](*s) if d==0 else 0. for s,d in zip(basis,doublons)])
quintet /= np.linalg.norm(quintet)
dip = charges @ np.array([-.5,.5,.5,-.5])


def ring(t_x,t_y,U,phase):
    seam = np.exp(1j*phase)*t_y*links[-1]
    fwd = t_x*(links[0]+links[2])+t_y*links[1]+seam
    h = np.diag(U*doublons)+fwd+fwd.conj().T
    h1 = 1j*(seam-seam.conj().T)
    h2 = -(seam+seam.conj().T)
    return h,h1,h2


def response(U,t_x=1.,t_y=1.,phase=math.pi):
    h,j,b=ring(t_x,t_y,U,phase)
    e,v=np.linalg.eigh(h)
    gap=e[1:]-e[0]
    assert min(gap)>1e-8
    g=v[:,0]
    inv=2/gap
    param=inv @ abs(v[:,1:].conj().T@(j@g))**2
    diam=(g.conj()@(b@g)).real
    alpha=inv @ abs(v[:,1:].conj().T@(dip*g))**2
    assert np.linalg.norm(h@quintet)<1e-12 and np.linalg.norm(dip*quintet)<1e-12
    return float(diam-param),float(alpha),float(e[0]),float(gap[0])


def clamp(U,gamma,replicas):
    k=response(U)[0]
    du=1e-4
    by_U=(response(U+du)[0]-response(U-du)[0])/(2*du)
    predicted=-gamma*(k-U*by_U)/2
    tk=lambda u: math.exp(-gamma*math.expm1(u))
    real=(response(U,tk(du))[0]-response(U,tk(-du))[0])/(2*du)
    assert abs(real-predicted)<4e-7
    # Independently measure change of double occupancy in the physical ground state.
    def doublon_readout(phi):
        h,_,_=ring(1,1,U,math.pi+phi)
        g=np.linalg.eigh(h)[1][:,0]
        return np.dot(abs(g)**2,doublons)
    phi=CFG["small_flux"]
    d0=doublon_readout(0.)
    d2=[2*(doublon_readout(v)-d0)/v**2 for v in (phi,phi/2)]
    measured=(4*d2[1]-d2[0])/3
    assert abs(measured-by_U)<2e-8
    return {"dK_dU":by_U,"d2_doublon_dflux2":float(measured),
            "single_ring_dK_du_fixed_flux":real,"force_contrast_per_cell_per_flux_squared":-replicas*real/2,
            "energy_gradient_force_contrast_per_cell_per_field_squared":-replicas*(real+2*k)/2}


def run():
    baseline=json.loads((HERE/CFG["previous_sea"]).read_bytes())
    e,M,_=baseline["coexisting_three_e_M_ratio"]
    target=1.4
    copies=CFG["replicas_per_face"]
    def point(U):
        k,a,E,gap=response(U)
        return {"U":U, "magnetic":k,"one_axis_electric":a,"net":k-2*target*a,
                "wave_ratio":(M+copies*k)/(e+2*copies*a),"singlet_energy":E,
                "ring_spin_zero_projection_gap":gap,"dimer_triplet_gap":(math.sqrt(U**2+16)-U)/2}
    settings=[point(U) for U in CFG["comparison_U"]]
    gap_checks=[]
    for lo,hi in CFG["root_brackets"]:
        grid=np.linspace(lo,hi,1+math.ceil((hi-lo)/.05))
        min_gap=min(response(float(value))[3] for value in grid)
        max_step=float(max(np.diff(grid)))
        lower_gap=min_gap-2*max_step-1e-10
        assert lower_gap>0
        gap_checks.append({"interval":[lo,hi],"grid_points":len(grid),"max_step":max_step,
                           "minimum_sampled_gap":min_gap,"uniform_lower_gap":lower_gap})
    roots=[]
    for lo,hi in CFG["root_brackets"]:
        sg=math.copysign(1,point(lo)["wave_ratio"]-target)
        assert sg*(point(hi)["wave_ratio"]-target)<0
        for _ in range(45):
            mid=(lo+hi)/2
            if sg*(point(mid)["wave_ratio"]-target)>0:
                lo=mid
            else:
                hi=mid
        roots.append(point((lo+hi)/2))
    U=CFG["calibration_U"]
    K,a,E,_=response(U)
    # A lower ground energy here than in S_z=1 establishes S=0 by spin rotation symmetry.
    _,hs=old_ring["ring"](3,1,1,U,math.pi,0)
    assert np.linalg.eigvalsh(hs)[0]>E+1e-6
    fid=point(U)
    detuned=response(U,phase=0)
    gap= fid["dimer_triplet_gap"]
    assert abs(4/gap-gap-U)<1e-11
    gamma=json.loads((HERE/CFG["strain_handle"]).read_bytes())["strain"]["log_slope"]
    return {"gap_certificates":gap_checks,"sweep":settings,"two_matched_U":roots,"strain_at_registered_U":clamp(U,gamma,copies),
            "unchanged_links_zero_instead_of_pi":{"K":detuned[0],"alpha":detuned[1]},
            "replicas_needed_at_registered_U":math.ceil((target*e-M)/(K-2*target*a)),
            "same_spin_projection_quintet":{"energy_per_ring":0.,"excitation_cost_per_cell":-3*copies*E,
            "ring_flux_and_applied_electric_response":0.,"wave_ratio":M/e},
            "loaded_at_registered_U":fid}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=1.5e-8,rtol=1e-7))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=run()
    dest=HERE/"results.json"
    if check:
        assert close(result,json.loads(dest.read_bytes()))
        print("3506 exact finite-ring spectrum, constitutive response and clamp checked")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
