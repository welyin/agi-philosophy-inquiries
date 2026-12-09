"""Two mirrored finite layered samples with a quantum slider, driven skin and axial mass probe."""
import argparse
import json
import os
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

HERE=Path(__file__).resolve().parent


def thermal(e,beta):
    un=np.exp(-beta*(e-e.min()))
    probabilities=un/un.sum()
    free=e.min()-np.log(un.sum())/beta
    return probabilities,float(free)


def setup(cfg,n):
    ring=json.loads((HERE/cfg["ring_inputs"]).read_bytes())
    forward=np.diag(ring["real_bonds"][:3],-1)
    forward[0,-1]=ring["real_bonds"][-1]
    ring_h=np.diag(ring["onsite"])-forward-forward.T
    force=np.zeros((4,4))
    force[1,2]=force[2,1]=-ring["edge_slope"]
    e,v=np.linalg.eigh(ring_h)
    p,_=thermal(e,ring["comparison_inverse_temperature"])
    f0=p@np.diag(v.T@force@v)
    wall=cfg["inner_hard_wall"]
    modes=np.arange(1,n+1)
    nodes=-wall+2*wall*modes/(n+1)
    s=np.sqrt(2/(n+1))*np.sin(np.pi*np.outer(modes,modes)/(n+1))
    t=(s*(np.pi*modes/(2*wall))**2/(2*cfg["half_sample_inner_mass"]))@s.T
    q=np.repeat(nodes,4)
    k=cfg["inner_spring"]+cfg["interlayer_spring"]
    h=np.kron(t,np.eye(4))+np.kron(np.eye(n),ring_h)-np.kron(np.diag(nodes),force)
    h+=np.diag(k*q*q/2+f0*q)
    return q,h


def fixed_geometry(q,cfg,y):
    a,b=cfg["inner_reference_radius"]+q,cfg["outer_reference_radius"]+y
    mi,ms=cfg["half_sample_inner_mass"],cfg["half_sample_surface_mass"]
    # Expectations over one copy suffice for a parity-matched pair.
    vals={"Q":q, "Q_square":q*q,"inner_second_moment":2*mi*a*a,
          "outer_second_moment":np.full_like(q,2*ms*b*b)}
    vals["second_moment"]=vals["inner_second_moment"]+vals["outer_second_moment"]
    for d in cfg["probe_axis_distances"]:
        vals[f"positive_potential_over_G_at_{d:g}"]=(
            mi*(1/(d-a)+1/(d+a))+ms*(1/(d-b)+1/(d+b)))
    return vals


def snapshot(q,h,cfg,beta,y,tidal=0):
    kc,ks=cfg["interlayer_spring"],cfg["surface_spring"]
    ops=fixed_geometry(q,cfg,y)
    # Per half -tidal*(M2 for both halves)/4.
    hy=h+np.diag(-kc*y*q+(kc+ks)*y*y/2-tidal*ops["second_moment"]/4)
    e,v=np.linalg.eigh(hy)
    p,free=thermal(e,beta)
    diagonal=(v*v)@p
    obs={name:diagonal@op for name,op in ops.items()}
    obs["external_load"]=2*((ks+kc)*y-kc*obs["Q"]-
                            tidal*cfg["half_sample_surface_mass"]*(cfg["outer_reference_radius"]+y))
    energy=p@e
    obs.update(joint_internal_energy=2*energy,free_energy=2*free,entropy=2*beta*(energy-free))
    return obs,e,v,p


def ramp(q,h,cfg,ymax,duration,base,e,v,p,step):
    kc,ks=cfg["interlayer_spring"],cfg["surface_spring"]
    ms=cfg["half_sample_surface_mass"]
    quantity=fixed_geometry(q,cfg,ymax)
    nstep=round(duration/step)
    assert nstep>=1
    dt=duration/nstep
    unitary=(v*np.exp(-1j*dt*e))@v.T
    keep=p>1e-15
    psi=(v[:,keep]*np.sqrt(p[keep])).astype(complex)
    trace=np.sum(p[keep])
    assert 1-trace<1e-13
    def profile(u):
        return (ymax*u**3*(10-15*u+6*u*u),
                ymax*30*u**2*(1-u)**2/duration,
                ymax*60*u*(1-u)*(1-2*u)/duration**2)
    def load(u,mean):
        y,speed,accel=profile(u)
        return 2*(ms*accel+(ks+kc)*y-kc*mean),speed
    old_power=0.
    work=0.
    midpoint=None
    for i in range(nstep):
        ymid=profile((i+.5)/nstep)[0]
        half=np.exp(1j*kc*ymid*q*dt/2)
        psi=half[:,None]*(unitary@(half[:,None]*psi))
        density=np.sum(abs(psi)**2,axis=1)/trace
        mean=density@q
        reaction,speed=load((i+1)/nstep,mean)
        power=reaction*speed
        work+=dt*(power+old_power)/2
        old_power=power
        if 2*(i+1)==nstep:
            midpoint=reaction
    assert midpoint is not None
    new={name:density@obj for name,obj in quantity.items()}
    new["external_load"]=reaction
    transformed=v.T@psi
    mean_h0=e@np.sum(abs(transformed)**2,axis=1)/trace
    final_energy=2*(mean_h0-kc*ymax*new["Q"]+(ks+kc)*ymax**2/2)
    delta={name:float(val-base[name]) for name,val in new.items()}
    return {"changes_from_initial":delta,"absolute_final_load":float(reaction),
            "absolute_midpoint_load":float(midpoint),"energy_gain_both_halves":float(final_energy-base["joint_internal_energy"]),
            "actuator_work_integrated":float(work),"work_energy_residual":float(work-final_energy+base["joint_internal_energy"])}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    q,h=setup(cfg,cfg["sine_grid_points"])
    amp=cfg["surface_amplitude"]
    b,c=cfg["inverse_temperatures"]
    initial,e,v,p=snapshot(q,h,cfg,b,0)
    warm,*_=snapshot(q,h,cfg,b,amp)
    cold,*_=snapshot(q,h,cfg,c,amp)
    heat={name:float(cold[name]-warm[name]) for name in warm}
    isothermal={name:float(warm[name]-initial[name]) for name in warm}
    dyn={}
    for time in cfg["ramp_durations"]:
        coarse=ramp(q,h,cfg,amp,time,initial,e,v,p,cfg["evolution_step"])
        fine=ramp(q,h,cfg,amp,time,initial,e,v,p,cfg["evolution_step"]/2)
        diff=max(abs(coarse["changes_from_initial"][k]-value) for k,value in fine["changes_from_initial"].items())
        fine["coarse_fine_max_observable_discrepancy"]=float(diff)
        assert diff<1e-3 and abs(fine["work_energy_residual"])<1e-6
        dyn[str(time)]=fine
    step=cfg["tidal_test_step"]
    hi=snapshot(q,h,cfg,b,amp,step)[0]
    lo=snapshot(q,h,cfg,b,amp,-step)[0]
    yhi=snapshot(q,h,cfg,b,amp+step)[0]
    ylo=snapshot(q,h,cfg,b,amp-step)[0]
    dload=(hi["external_load"]-lo["external_load"])/(2*step)
    dm=(yhi["second_moment"]-ylo["second_moment"])/(2*step)
    np.testing.assert_allclose(dload,-dm/2,atol=1e-5)
    qr,hr=setup(cfg,68)
    br,er,vr,pr=snapshot(qr,hr,cfg,b,0)
    hot_check=snapshot(qr,hr,cfg,b,amp)[0]
    cold_check=snapshot(qr,hr,cfg,c,amp)[0]
    refined=ramp(qr,hr,cfg,amp,12.,br,er,vr,pr,cfg["evolution_step"]/2)
    dx=cold_check["second_moment"]-hot_check["second_moment"]-heat["second_moment"]
    dy=refined["changes_from_initial"]["inner_second_moment"]-dyn["12.0"]["changes_from_initial"]["inner_second_moment"]
    assert abs(dx)<3e-5 and abs(dy)<2e-6
    return {"baseline":initial,"isothermal_load_changes":isothermal,"fixed_surface_cooling_changes":heat,
            "grid_52_to_68":{"cooling_moment_change":dx,"ramp_inner_moment_change":dy},
            "isolated_ramps":dyn,"equilibrium_tide_check":{"d_load_d_tide":dload,
                "minus_half_d_second_moment_d_surface":-dm/2}}


def compare(data,saved):
    if isinstance(data,dict):
        assert data.keys()==saved.keys()
        for key in data:
            compare(data[key],saved[key])
    else:
        np.testing.assert_allclose(data,saved,rtol=2e-6,atol=2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=calculate()
    path=HERE/"results.json"
    if args.check:
        compare(data,json.loads(path.read_bytes()))
        print("3291 finite layered quantum sample: heat, loads, weak field, work and equal-boundary drives verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
