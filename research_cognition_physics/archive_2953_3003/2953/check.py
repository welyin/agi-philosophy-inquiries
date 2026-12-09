"""Local message, local calorimetry and two real cuts on a finite quantum rail."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def read(path):
    return json.loads((HERE/path).read_bytes())


def physical(cfg):
    spec=importlib.util.spec_from_file_location("local_pair",HERE/cfg["two_cargo_material"])
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    states,h,partners,energies=old.build(2,"hard",read(cfg["recoil"]))
    h-=h[0,0]*np.eye(len(h))
    s=read(cfg["geometry"])["s"]
    l=read(cfg["link"])
    high=l["single_bond_half_gap_at_l_over_a_0p9"]
    low=l["single_bond_half_gap_at_l_over_a_1p1"]
    j=math.sqrt(high*low)*math.exp(-math.log(high/low)/.2*(math.sqrt(math.cosh(2*s))-1))
    return h,j,energies-energies[0],states,partners


def build_row(site_weight):
    # Half of each physical hopping link is assigned to each adjacent cell.
    return (site_weight[1:]+site_weight[:-1])/2


def apply(psi,h,j,rows,links):
    n=len(rows)
    g=psi[:n*n].reshape(n,n)
    dock=psi[n*n:].reshape(n,-1)
    og=np.zeros_like(g)
    og[1:]-=j*links[:,None]*g[:-1]
    og[:-1]-=j*links[:,None]*g[1:]
    og[:,1:]-=j*links*g[:,:-1]
    og[:,:-1]-=j*links*g[:,1:]
    b=h[0,1:]
    dg=np.diag_indices(n)
    og[dg]+=rows*(dock@b)
    od=rows[:,None]*(dock@h[1:,1:].T+g[dg][:,None]*b)
    return np.r_[og.ravel(),od.ravel()]


def local_numbers(psi,mask,n):
    free=abs(psi[:n*n].reshape(n,n))**2
    closed=abs(psi[n*n:].reshape(n,-1))**2
    return float(free[mask].sum()+closed[mask].sum()),float(closed.sum())


def step_wave(psi,time,order,apply_h):
    out=psi.copy()
    term=psi
    for k in range(1,order+1):
        term=(-1j*time/k)*apply_h(term)
        out+=term
    return out


def hopping_bound(j,t,d):
    # Start support extends to the rightmost of the two sending sites.
    if t==0:return 0.
    if d<=2*j*t:return 1.
    mu=math.acosh(d/(2*j*t))
    return min(1.,.5*(1+math.exp(-2*mu))*math.exp(-2*mu*d+4*j*t*math.sinh(mu)))


def run(settings,cfg,phase):
    h,j,energy_books,states,partners=settings
    x=np.arange(-cfg["half_length"],cfg["half_length"]+1)
    n=len(x)
    ones=np.ones(n)
    links=np.ones(n-1)
    cut_set=cfg["first_sites_held_by_receiver"]
    masks={r:(x>=r) for r in cut_set}
    def entire(p):
        return apply(p,h,j,ones,links)
    start=cfg["tag_A_initial_sites"]
    by=cfg["tag_B_initial_site"]
    psi=np.zeros(n*n+n*(len(h)-1),complex)
    grid=psi[:n*n].reshape(n,n)
    grid[start[0]-x[0],by-x[0]]=1/math.sqrt(2)
    grid[start[1]-x[0],by-x[0]]=np.exp(1j*phase*math.pi)/math.sqrt(2)
    dt=cfg["step"]
    norm_bound=4*j+np.linalg.norm(h,2)
    order=cfg["taylor_order"]
    sim_error=math.expm1(round(cfg["observation_end"]/dt)*math.log1p((norm_bound*dt)**(order+1)/math.factorial(order+1)))
    energy_start=float(np.vdot(psi,entire(psi)).real)
    betas=cfg["hot_cold_inverse_temperatures"]
    oldgap=cfg["thermal_register_positive_gap"]
    frac=lambda beta,gap: 1/(1+math.exp(beta*gap))
    de=oldgap*(frac(betas[0],oldgap)-frac(betas[1],oldgap))
    # f = gap*(p_h-p_c): a uniform Lipschitz bound, using |p'| <= 1/4.
    eg=cfg["gap_halfwidth"]
    eb=cfg["inverse_temperature_halfwidth"]
    ed=eg*(1+(oldgap+eg)*sum(v+eb for v in betas)/4)+(oldgap+eg)**2*eb/2
    times=[]; curves={r:[] for r in cut_set}
    currents={r:[] for r in cut_set}
    snapshots={}
    pcrit=1-2*cfg["requested_maximal_one_shot_error"]
    # Edge commutator has norm j: only A's one open hopping link crosses each cut.
    cap=j
    sampling=math.sqrt(math.log(2*cfg["designated_probability_count"]/cfg["family_failure"])/(2*cfg["launches_per_designated_time"]))
    for k in range(round(cfg["observation_end"]/dt)+1):
        t=k*dt
        times.append(t)
        requested=any(abs(target-t)<1e-11 for target in cfg["holdout_times"])
        hpsi=entire(psi)
        for r,mask in masks.items():
            p,pc=local_numbers(psi,mask,n)
            curves[r].append(p)
            weights=mask.astype(float)
            hr=apply(psi,h,j,weights,build_row(weights))
            flow=2*float(np.vdot(hr,hpsi).imag)
            currents[r].append(flow)
            if not requested: continue
            hl=hpsi-hr
            right=float(np.vdot(psi,hr).real)
            left=float(np.vdot(psi,hl).real)
            assert abs(right+left-energy_start)<6e-12
            samples=np.array(currents[r])
            integrated=dt*(samples[0]+samples[-1]+4*samples[1:-1:2].sum()+2*samples[2:-1:2].sum())/3
            assert k%2==0 and abs(integrated-right)<2e-9
            pdot=2*float(np.vdot(psi[:n*n].reshape(n,n)[r-x[0]],-j*psi[:n*n].reshape(n,n)[r-x[0]-1]).imag)
            assert abs(pdot)<=j+1e-13
            plus=step_wave(psi,1e-4,7,entire)
            minus=step_wave(psi,-1e-4,7,entire)
            qdot=(local_numbers(plus,mask,n)[0]-local_numbers(minus,mask,n)[0])/2e-4
            assert abs(qdot-pdot)<1e-8
            energy_pair=lambda u:float(np.vdot(u,apply(u,h,j,weights,build_row(weights))).real)
            assert abs((energy_pair(plus)-energy_pair(minus))/2e-4-flow)<1e-8
            # Independently read the four diagonal local ledgers, hopping, and conversion.
            dock=psi[n*n:].reshape(n,-1)
            bank=(abs(dock[mask])**2).sum(axis=0)@energy_books[1:]
            nophot=np.diag(np.diag(h))
            qpart=apply(psi,nophot,0.,weights,np.zeros(n-1))
            hopping=apply(psi,h*0,j,weights,build_row(weights))
            conv=float(np.vdot(psi,hr-qpart-hopping).real)
            hop_energy=float(np.vdot(psi,hopping).real)
            assert abs(right-bank.sum()-hop_energy-conv)<2e-13
            model_err=2*t*cfg["whole_generator_error_in_orbit"]+j*cfg["clock_halfwidth"]+2*sim_error
            snapshots[f"t_{k:03d}_cut_{r}"]=dict(time=t,cut=r,receiver_trace_distance=p,
                optimum_success=(1+p)/2,closed_weight=pc,receiver_orbital_energy=right,
                complement_orbital_energy=left,orbital_cut_current=flow,integrated_orbital_cut_current=float(integrated),
                particle_cut_current=pdot,
                bank_cargo_recoil_light_parking=bank.tolist(),right_conversion_energy=conv,
                right_hopping_energy=hop_energy,hot_right_energy=right+oldgap*frac(betas[0],oldgap)*p,
                cold_right_energy=right+oldgap*frac(betas[1],oldgap)*p,
                hot_minus_cold_energy=de*p,hot_minus_cold_current=de*pdot,
                number_all_event_halfwidth=model_err+cfg["all_event_preparation_detection_bias"]+sampling,
                thermal_difference_halfwidth=(de+ed)*model_err+p*ed+cfg["differential_energy_meter_bias"],
                tagged_tail_bound=hopping_bound(j,t,r-start[1]))
        if k<round(cfg["observation_end"]/dt):
            psi=step_wave(psi,dt,order,entire)
    assert abs(np.vdot(psi,psi)-1)<1e-11
    search={}
    tarr=np.array(times)
    for r,prob in curves.items():
        curve=np.array(prob)
        def first_range(width):
            # Every earlier subinterval is covered by its two endpoints and the Lipschitz bound.
            candidates=np.where(np.maximum((curve+width)[:-1], (curve+width)[1:])+cap*dt/2>=pcrit)[0]
            certain=np.where(curve-width>=pcrit)[0]
            return {"first_possible_from":float(tarr[candidates[0]]) if len(candidates) else None,
                    "achieved_no_later_than":float(tarr[certain[0]]) if len(certain) else None}
        search[str(r)]=dict(model_bracket=first_range(np.full_like(tarr,2*sim_error)),
            calibrated_orbit_bracket=first_range(2*tarr*cfg["whole_generator_error_in_orbit"]+cap*cfg["clock_halfwidth"]+2*sim_error),
            maximum_sampled_probability=float(curve.max()))
    return dict(input_phase_over_pi=phase,initial_motion_energy=energy_start,crossings=search,
                analytic_tagged_upper_at_t10_cut2=hopping_bound(j,10,cut_set[0]-start[1]),
                actual_tagged_probability_at_t10_cut2=curves[cut_set[0]][round(10/dt)],
                conditional_spin_heat_per_arrival=de,numerical_state_error_bound=sim_error,snapshots=snapshots)


def calculate(cfg):
    setting=physical(cfg)
    return dict(link=setting[1],free_maximum_velocity_in_cells_per_time=2*setting[1],
                preparations={str(phase):run(setting,cfg,phase) for phase in cfg["preparation_phase_over_pi"]})


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):verify(x,y)
    elif a is None:
        assert b is None
    else:
        assert math.isclose(a,b,abs_tol=3e-12,rel_tol=2e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    opts=p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--check",action="store_true")
    opts.add_argument("--write",action="store_true")
    flags=p.parse_args()
    result=calculate(read("inputs.json"))
    path=HERE/"results.json"
    if flags.write:path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        verify(result,json.loads(path.read_bytes()))
        print("2953: interacting local rail, finite communication and complete section energy verified")
