"""Six-face medium: filled-ring stress, finite waves and a non-Abelian unstable direction."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def ring_energy(edges,t):
    n=len(edges[0])
    h=np.zeros((4*n,4*n),complex)
    for i,u in enumerate(edges):
        j=(i+1)%4
        a,b=slice(i*n,(i+1)*n),slice(j*n,(j+1)*n)
        h[b,a]=-t*u
        h[a,b]=-t*u.conj().T
    spec=np.linalg.eigvalsh(h)
    return spec[:n].sum(),spec[n]-spec[n-1]


def commuting_face(angles,t):
    one=np.eye(len(angles))
    return ring_energy([one,one,one,np.diag(np.exp(1j*angles))],t)


def finite_stress(cfg):
    t=cfg["hopping"]
    theta=cfg["background_flux"]
    h=np.array(cfg["flux_generator"])
    q=2*math.pi*cfg["beat_index"]/cfg["sites_per_axis"]
    n=cfg["support_link"]
    eps=cfg["standing_flux_amplitude"]
    flux=eps*np.cos(q*np.array([n-1,n]))
    rows={}
    for label in ("Y","Z"):
        gen=np.array(cfg["probe_"+label])
        def energy(shift):
            return sum(commuting_face((theta+sign*shift)*h+f*gen,t)[0]
                       for sign,f in zip([1,-1],flux))
        step=1.e-4
        torque=(energy(-step)-energy(step))/(2*step)
        target=t*math.sin(theta/4)*(math.cos(flux[1]/8)-math.cos(flux[0]/8)) if label=="Y" else 0.
        assert abs(torque-target)<2e-10
        rows[label]={"finite_ring_torque":torque,"analytic_torque":target}
    return rows


def unstable_cell(cfg):
    t=cfg["hopping"]
    theta=cfg["background_flux"]
    eps=cfg["off_diagonal_variation"]
    one=np.eye(4,dtype=complex)
    x=np.array([[0.,1.],[1.,0.]])
    y=np.array([[0.,-1j],[1j,0.]])
    def lifted(gen):
        m=one.copy()
        m[:2,:2]=math.cos(eps)*np.eye(2)+1j*math.sin(eps)*gen
        return m
    uy=[np.diag(np.exp(-1j*j*theta*np.array([1,-1,0,0]))) for j in range(4)]
    def readings(change):
        links=uy.copy()
        uxs=[one]*4
        if change:
            uxs[0]=lifted(y)
            links[0]=lifted(x)@links[0]
        return [ring_energy([links[i].conj().T,uxs[i].conj().T,links[(i+1)%4],uxs[i]],t)[0]
                for i in range(4)]
    shifts=np.array(readings(True))-readings(False)
    predicted=-4*t*(math.cos(math.acos(math.sin(2*eps)*math.sin(eps))/4)-math.cos(theta/4))
    assert abs(shifts[0]-predicted)<2e-13 and max(abs(shifts[1:]))<2e-13
    return {"four_xy_energy_changes":shifts.tolist(),"analytic_total":predicted}


def calculate(cfg):
    t,I=cfg["hopping"],cfg["link_inertia"]
    theta=cfg["background_flux"]
    n=cfg["sites_per_axis"]
    assert abs(n*theta/(2*np.pi)-round(n*theta/(2*np.pi)))<1e-12
    assert cfg["spacing"]==1
    internal=np.diag(np.exp(1j*np.array(cfg["internal_link_phases"])))
    assert abs(np.linalg.det(internal)-1)<1e-13
    loaded=np.diag(np.exp(1j*(theta*np.array(cfg["flux_generator"])+.24*np.array(cfg["probe_Y"]))))
    mixed_energy,mixed_gap=ring_energy([loaded,internal,loaded.conj().T,internal.conj().T],t)
    assert abs(mixed_energy+8*t)<1e-13 and abs(mixed_gap-2*t)<1e-13
    c=math.cos(theta/4)
    ratio=(1+c)/2
    # Three faces contain each link, including its reduced internal-direction face.
    base_mass=I+3/(4*t)
    y_mass=I+2/(4*t)+.5*(1+c/math.cos(theta/2))/(4*t)
    vz=math.sqrt(t/(8*base_mass))
    vx=math.sqrt(t*ratio/(8*y_mass))
    vy_z=math.sqrt(t/(8*y_mass))
    rows=[]
    for idx in cfg["mode_indices"]:
        q=2*math.pi*idx/n
        hat=2*math.sin(q/2)
        rows.append({"k":idx,"q":q,
            "BO_Y_x":hat*math.sqrt(t*ratio/(8*I)), "BO_Y_z_Z_x_Z_z":hat*math.sqrt(t/(8*I)),
            "soft_mass_Y_x":hat*vx,"soft_mass_Y_z":hat*vy_z,"soft_mass_Z":hat*vz})
    b=next(row for row in rows if row["k"]==cfg["beat_index"])
    pulse_time=math.pi/(b["soft_mass_Z"]-b["soft_mass_Y_x"])
    side_leak=math.sin((b["soft_mass_Z"]-b["soft_mass_Y_z"])*pulse_time/2)**2
    gaps=commuting_face(theta*np.array(cfg["flux_generator"]),t)[1]
    assert abs(gaps-2*t*(c-math.sin(theta/4)))<2e-14
    dp=1e-3
    for key,f in [("Y",ratio),("Z",1.)]:
        gen=np.array(cfg["probe_"+key])
        bias=theta*np.array(cfg["flux_generator"])
        energy=lambda s:commuting_face(bias+s*gen,t)[0]
        curvature=(energy(dp)+energy(-dp)-2*energy(0))/dp**2
        assert abs(curvature-t*f/8)<2e-8
    return {"static_yx_stiffness_over_zz":ratio,"min_particle_hole_gap":gaps,
            "zero_flux_total_soft_mass":base_mass,"finite_flux_Y_total_soft_mass":y_mass,
            "soft_squared_speed_over_zero_flux":{"Y_x":(vx/vz)**2,"Y_z":(vy_z/vz)**2,"Z":1.},
            "soft_direction_double_ratio":vx/vy_z,"finite_box_modes":rows,
            "beat_time_from_soft_mass":pulse_time,"orthogonal_readout_z_soft_mass":side_leak,
            "finite_amplitude_support":finite_stress(cfg)}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    out=calculate(cfg)
    out["charged_trial"]=unstable_cell(cfg)
    stable_cfg=dict(cfg,background_flux=cfg["stability_test_flux"],
                    internal_link_phases=np.pi*np.array(cfg["stability_test_internal_phases_over_pi"]))
    out["weak_flux_with_nondegenerate_internal_link"]=calculate(stable_cfg)
    target=HERE/"results.json"
    if p.parse_args().check:
        assert equal(out,json.loads(target.read_bytes()))
    else:
        target.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3344 finite filled-band stress, transfer, inertia and unstable four-site cell verified")
