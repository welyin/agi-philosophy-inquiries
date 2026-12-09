"""Four actual internal endpoints on each site of a staggered nearest-neighbor graph."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def endpoint_chain(j):
    return j*(np.eye(4,k=1)+np.eye(4,k=-1))


def spatial_cell():
    gammas=[np.zeros((8,8)) for _ in range(3)]
    parity=np.zeros((8,8))
    for s in range(8):
        parity[s,s]=(-1)**s.bit_count()
        for i in range(3):
            gammas[i][s,s^(1<<i)]=(-1)**((s&((1<<i)-1)).bit_count())
    return gammas,parity


def bloch(p,hops,inside):
    gamma,parity=spatial_cell()
    f=2*hops*np.sin(p)
    space=sum(v*g for v,g in zip(f,gamma))
    chain=endpoint_chain(inside)
    h=np.kron(space,np.eye(4))+np.kron(parity,chain)
    ds=np.linalg.eigvalsh(chain)
    exact=np.sort(np.tile(np.concatenate((np.sqrt(ds**2+f@f),-np.sqrt(ds**2+f@f))),4))
    assert np.max(np.abs(np.linalg.eigvalsh(h)-exact))<2e-13
    return space,chain,h


def ports(p,hops,inside):
    space,chain,h=bloch(p,hops,inside)
    f=2*hops*np.sin(p)
    mag=np.linalg.norm(f)
    basis=np.zeros(8)
    basis[0]=1.
    states=[]
    masses=[]
    energies=[]
    for r in (1,2):
        internal=np.sqrt(.4)*np.sin(np.arange(1,5)*r*math.pi/5)
        mass=2*inside*math.cos(r*math.pi/5)
        theta=math.atan2(mag,mass)
        spatial=math.cos(theta/2)*basis
        if mag:
            spatial+=math.sin(theta/2)*(space@basis)/mag
        state=np.kron(spatial,internal)
        energy=math.hypot(mass,mag)
        assert np.linalg.norm(h@state-energy*state)<2e-13
        states.append(state)
        masses.append(mass)
        energies.append(energy)
    detector=np.kron(np.eye(8),np.diag([1,0,0,-1]))
    d=float(states[0]@detector@states[1])
    assert max(abs(v@detector@v) for v in states)<2e-14
    velocity_base=4*hops**2*np.sin(p)*np.cos(p)
    return {"positive_energies_heavy_light":energies,"common_lattice_P_squared":float(f@f),
            "beat":energies[0]-energies[1],"matrix_element_outer_site_imbalance":d,
            "drift_heavy_light":[(velocity_base/E).tolist() for E in energies]}


def disordered(config,inside):
    shape=tuple(config["sites"])
    sites=list(itertools.product(*[range(l) for l in shape]))
    labels={x:n for n,x in enumerate(sites)}
    rng=np.random.default_rng(config["seed"])
    h=np.zeros((len(sites),len(sites)),complex)
    for n in sites:
        for i in range(3):
            m=list(n)
            m[i]=(m[i]+1)%shape[i]
            row,col=labels[n],labels[tuple(m)]
            amp=rng.uniform(*config["edge_amplitude_range"])
            phase=rng.uniform(*config["edge_phase_range"])
            h[row,col]=-1j*(-1)**sum(n[:i])*amp*np.exp(1j*phase)
            h[col,row]=h[row,col].conjugate()
    parity=np.diag([(-1)**sum(n) for n in sites])
    d=endpoint_chain(inside)
    full=np.kron(h,np.eye(4))+np.kron(parity,d)
    spatial2=np.linalg.eigvalsh(h)**2
    predicted=np.sort((spatial2[:,None]+np.linalg.eigvalsh(d)[None,:]**2).ravel())
    measured=np.sort(np.linalg.eigvalsh(full)**2)
    assert max(abs(measured-predicted))<4e-12
    return {"orbital_dimension":len(full),"first_three_spatial_squared_levels":sorted(spatial2)[:3],
            "lowest_full_absolute_energy":math.sqrt(measured[0]),
            "highest_full_absolute_energy":math.sqrt(measured[-1])}


def moving_readout(cfg,j,inside):
    sides=cfg["sides"]
    v=cfg["target_velocity"]
    rows=[]
    for mode in (1,2):
        mass=2*inside*math.cos(mode*math.pi/5)
        def speed(k):
            return 4*j*j*math.sin(k)*math.cos(k)/math.hypot(mass,2*j*math.sin(k))
        lo,hi=0.,math.pi/6
        assert speed(lo)<v<speed(hi)
        for _ in range(64):
            mid=(lo+hi)/2
            if speed(mid)<v:
                lo=mid
            else:
                hi=mid
        index=round((lo+hi)/2*sides[0]/(2*math.pi))
        k=2*math.pi*index/sides[0]
        rows.append((k,math.hypot(mass,2*j*math.sin(k)),speed(k),
                     math.cos(math.atan2(2*j*math.sin(k),mass)/2),index))
    dk=rows[0][0]-rows[1][0]
    de=rows[0][1]-rows[1][1]
    omega=de-v*dk
    even_overlap=(4/5)*math.sin(math.pi/5)*math.sin(2*math.pi/5)*rows[0][3]*rows[1][3]
    cells=math.prod(sides)//8
    source={}
    for x in cfg["even_x_receiver_sites"]:
        t=x/v
        source[str(x)]={"t":t,"tagged_local_site_number_difference":even_overlap*math.cos(omega*t)/cells}
    return {"heavy_light_indices":[row[4] for row in rows],"heavy_light_velocities":[row[2] for row in rows],
            "fixed_site_beat":de,"moving_site_beat":omega,
            "continuum_clock_prediction":inside*math.sqrt(1-(v/(2*j))**2),
            "maximum_relative_drift_by_last_readout":abs(rows[0][2]-rows[1][2])*max(cfg["even_x_receiver_sites"])/v,
            "local_counts":source}


def run(params):
    hops=np.array(params["spatial_axis_hoppings"])
    inside=params["internal_open_path_hopping"]
    packet=params["packet"]
    L=packet["periodic_side"]
    center=2*math.pi/L*np.array(packet["momentum_center_indices"])
    central=ports(center,hops,inside)
    rows=[]
    for offset in packet["x_index_offsets"]:
        p=center.copy()
        p[0]+=2*math.pi*offset/L
        rows.append(ports(p,hops,inside))
    weights=np.array(packet["x_index_weights"],float)
    weights/=weights.sum()
    amps=np.array([row["matrix_element_outer_site_imbalance"] for row in rows])
    omega=np.array([row["beat"] for row in rows])
    read={}
    for t in packet["times"]:
        signal=weights@(amps*np.exp(-1j*omega*t))
        read[str(t)]={"actual_site_imbalance":float(signal.real),
                      "quadrature_visibility_over_t0":float(abs(signal)/(weights@amps))}
    xi=params["diagonal_competing_hopping_over_J"]
    ms=2*inside*np.cos(np.arange(1,3)*math.pi/5)
    f=2*hops*np.sin(center)
    comp=np.sqrt(ms**2+np.sum(f[1:]**2)+f[0]**2*(1+xi*ms/inside)**2)
    return {"positive_rest_heavy_light":ms.tolist(),"original_half_filled_quanta":2*L**3,
            "zero_momentum":ports(np.zeros(3),hops,inside),"heldout_oblique":central,
            "packet_beat_min_max":[float(min(omega)),float(max(omega))],"finite_packet":read,
            "moving_receiver":moving_readout(params["moving_local_clock"],hops[0],inside),
            "disordered_common_edges":disordered(params["static_disorder_check"],inside),
            "crossed_edge_countermodel":{"same_rest":ms.tolist(),"heldout_E2_difference":float(comp[0]**2-comp[1]**2),
                "heldout_beat":float(comp[0]-comp[1]),
                "axial_squared_slope_heavy_over_light":float(((1+xi*ms[0]/inside)/(1+xi*ms[1]/inside))**2)}}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=1e-11)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    vals=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    dest=HERE/"results.json"
    if args.check:
        assert matches(vals,json.loads(dest.read_text(encoding="utf8")))
        print("3408 full bands, disordered edges and tagged time receiver OK")
    else:
        dest.write_text(json.dumps(vals,indent=2)+"\n",encoding="utf8")
