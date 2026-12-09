"""One two-cargo contact on a measured, volume-preserving material frame."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def read(name):
    return json.loads((HERE/name).read_bytes())


def apparatus(cfg):
    old=read(cfg["local_material"])
    motion=read(cfg["motion_setting"])
    spec=importlib.util.spec_from_file_location("joint_contact",HERE/cfg["contact_script"])
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _,h,_,_=module.build(2,cfg["layout"],old)
    q,b=h[1:,1:]-h[0,0]*np.eye(len(h)-1),h[0,1:]
    qe,vec=np.linalg.eigh(q)
    bw=abs(vec.T@b)**2
    n=motion["each_tag_sites_per_axis"]
    ell=motion["total_momentum_indices_x"][-1]
    c=math.cos(math.pi*ell/n)
    # Group only physically degenerate ± relative momenta. Each of n^3
    # physical open states still enters the resolvent with its multiplicity.
    j=np.arange(n)
    folded_x=np.minimum((2*j-ell)%(2*n),(ell-2*j)%(2*n))
    folded_y=np.minimum((2*j)%(2*n),(-2*j)%(2*n))
    x,nx=np.unique(folded_x,return_counts=True)
    y,ny=np.unique(folded_y,return_counts=True)
    axes=(c*np.cos(math.pi*x[:,None,None]/n),np.cos(math.pi*y[None,:,None]/n),np.cos(math.pi*y[None,None,:]/n))
    weight=nx[:,None,None]*ny[None,:,None]*ny[None,None,:]/n**3
    lower=cfg["single_bond_half_gap_at_l_over_a_1p1"]
    upper=cfg["single_bond_half_gap_at_l_over_a_0p9"]
    kappa=math.log(upper/lower)/.2
    coupling=math.sqrt(upper*lower)
    assert math.isclose(coupling,motion["single_particle_hop"],abs_tol=1e-15)
    return qe,bw,axes,weight,kappa,coupling,n,old["support_mass"]


def frame(theta,s):
    theta=math.radians(theta)
    rotation=np.array([[math.cos(theta),-math.sin(theta),0.],[math.sin(theta),math.cos(theta),0.],[0,0,1.]])
    g=rotation@np.diag([1.,-1.,0.])@rotation.T
    f=(rotation*np.array([math.exp(s),math.exp(-s),1.]))@rotation.T
    df=g@f
    assert abs(np.linalg.det(f)-1)<1e-14
    length=np.linalg.norm(f,axis=0)
    dl=np.sum(f*df,axis=0)/length
    directions=f/length
    dd=df/length-directions*(dl/length)
    gram=directions.T@directions
    dgram=dd.T@directions+directions.T@dd
    i,j=np.triu_indices(3,1)
    angular=float(gram[i,j]@gram[i,j])
    da=float(2*gram[i,j]@dgram[i,j])
    return length,dl,angular,da


def at(theta,s,corner,settings,cfg):
    qe,bw,axes,weight,kappa,j0,n,mass=settings
    length,dl,ang,dang=frame(theta,s)
    hops=j0*np.exp(-kappa*(length-1))
    dh=-kappa*hops*dl
    energies=-4*sum(j*a for j,a in zip(hops,axes))
    de=-4*sum(j*a for j,a in zip(dh,axes))
    free=float(energies[0,0,0])
    dfree=float(de[0,0,0])
    assert abs(free-energies.min())<1e-13
    closed=qe+corner*ang
    assert closed.min()>free
    relative=energies-free
    def equation(gap):
        return 1+np.sum(weight/(relative+gap))*np.sum(bw/(free-gap-closed))
    low,high=1e-11,1.
    assert equation(low)<0<equation(high)
    for _ in range(53):
        gap=(low+high)/2
        if equation(gap)<0:
            low=gap
        else:
            high=gap
    gap=(low+high)/2
    e=free-gap
    vertex=np.sum(bw/(e-closed))
    inner=np.sum(bw/(e-closed)**2)
    outer=weight*(vertex/(e-energies))**2
    norm=np.sum(outer)+inner
    on_der=float((np.sum(outer*de)+inner*corner*dang)/norm)
    # Force on the shape coordinate is minus the energy derivative.
    excess=on_der-dfree
    dx=cfg["linear_actuator_length_per_log_strain_in_a"]
    eta=12*cfg["single_bond_error_including_measured_length"]+cfg["other_full_endpoint_generator_error"]
    assert gap>2*eta
    norm_prime=max(float(np.max(abs(de))),abs(corner*dang))
    # Adjacent center-coupled eigenvalues interlace the bottom of H_free ⊕ Q.
    # The off-state is prepared in the explicitly tracked momentum state.
    state_error=cfg["each_state_preparation_trace_distance"]
    derivative_error=2*cfg["full_each_derivative_generator_error"]+cfg["differential_force_transducer_error_times_actuator_length"]
    force_error=derivative_error+2*norm_prime*(2*state_error+eta/(gap-eta))
    inertia=mass*n**3*(n**2-1)*math.cosh(2*s)/6
    return dict(strain=s,angle_degrees=theta,angle_cost_coefficient=corner,physical_lengths=length.tolist(),
                measured_link_hops=hops.tolist(),face_angular_invariant=ang,free_minimum=free,pair_energy=e,
                positive_binding=gap,closed_probability=float(inner/norm),on_derivative=on_der,
                off_derivative=dfree,extra_holding_force_times_stroke_length=excess,
                reaction_on_frame_in_energy_per_a=-excess/dx,
                conditional_force_halfwidth_times_stroke_length=force_error,
                cell_frames_inertia_in_mass_a_squared=inertia)


def calculate(cfg):
    settings=apparatus(cfg)
    values={}
    eta=12*cfg["single_bond_error_including_measured_length"]+cfg["other_full_endpoint_generator_error"]
    endpoint=cfg["single_endpoint_gap_readout_and_preparation_error"]
    integrated_error=4*eta+cfg["double_run_integrated_work_background_and_nonadiabatic_error"]
    for name,corner in [("length_only",0.),("loaded_corner",cfg["additional_corner_spring_energy"])]:
        values[name]={}
        for theta in cfg["principal_axis_angles_degrees"]:
            rows=[at(theta,s,corner,settings,cfg) for s in cfg["strains"]]
            for row in rows:
                row["excess_work_from_zero"]=rows[1]["positive_binding"]-row["positive_binding"]
            values[name][str(theta)]=rows
    for lo,hi in zip(values["length_only"]["0"],values["loaded_corner"]["0"]):
        assert abs(lo["pair_energy"]-hi["pair_energy"])<1e-14
    for name,cost in [("length_only",0.),("loaded_corner",cfg["additional_corner_spring_energy"])]:
        f0=values[name]["0"][1]["extra_holding_force_times_stroke_length"]
        for angle in cfg["principal_axis_angles_degrees"]:
            center=values[name][str(angle)][1]
            assert abs(center["extra_holding_force_times_stroke_length"]-math.cos(2*math.radians(angle))*f0)<2e-13
        # Integrate independent analytic force tickets over the retained 45-degree stroke.
        nodes,ws=np.polynomial.legendre.leggauss(10)
        end=cfg["strains"][-1]
        integrated=end/2*sum(w*at(45,end*(x+1)/2,cost,settings,cfg)["extra_holding_force_times_stroke_length"]
                             for x,w in zip(nodes,ws))
        target=values[name]["45"][-1]["excess_work_from_zero"]
        assert abs(integrated-target)<2e-12
    blind=values["length_only"]["45"][-1]
    rival=values["loaded_corner"]["45"][-1]
    split=abs(blind["excess_work_from_zero"]-rival["excess_work_from_zero"])
    assert split>2*integrated_error
    return dict(layouts=values,single_bond_slope=settings[4],endpoint_binding_halfwidth=2*eta+endpoint,
                integrated_double_run_work_halfwidth=integrated_error,corner_holdout_separation=split,
                spring_baseline_endpoint_energy=.5*cfg["registered_effective_frame_stiffness_in_energy_per_a_squared"]*
                    (cfg["linear_actuator_length_per_log_strain_in_a"]*cfg["strains"][-1])**2)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=1e-10,rel_tol=3e-11),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    flags=p.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write",action="store_true")
    flags.add_argument("--check",action="store_true")
    args=p.parse_args()
    results=calculate(read("inputs.json"))
    out=HERE/"results.json"
    if args.write:
        out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        compare(results,json.loads(out.read_bytes()))
        print("2947: same moving pair, deformed links, finite source force, work and angular control verified")
