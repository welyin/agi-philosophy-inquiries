"""Uniform waiting times turn two ordinary position counters into a beat readout."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
def read(p): return json.loads((HERE/p).read_text(encoding="utf8"))
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,HERE/path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

def window(delta,t,dt):
    # Mean of exp(-2*pi*i*delta*(k+1/2)*dt), including high-energy aliases.
    count=round(t/dt)
    assert abs(count*dt-t)<1e-12
    turns=delta*dt
    frac=turns-np.rint(turns)
    return (np.exp(-1j*np.pi*(turns+(count-1)*frac))
            *np.sinc(count*frac)/np.sinc(frac))

def link(el,er,phi,j,t):
    # Quartet plus 149 uncoupled spectator pairs, exactly the 3793 energy linkage.
    four=np.array([[1,1,1,1],[1,np.exp(1j*phi),-1,-np.exp(1j*phi)],
                   [1,-1,1,-1],[1,-np.exp(1j*phi),-1,np.exp(1j*phi)]])/2
    h=np.block([[np.diag(el[:4]),-j*four.conj().T],[-j*four,np.diag(er[:4])]])
    e,v=np.linalg.eigh(h)
    block=v[4:]@(np.exp(-2j*np.pi*t*e)[:,None]*v[:4].conj().T)
    mean=(el+er)/2;rad=np.hypot((el-er)/2,j)
    tr=np.diag(1j*j/rad*np.sin(2*np.pi*rad*t)*np.exp(-2j*np.pi*t*mean))
    tr[:4,:4]=block
    return tr

def run(cfg):
    old=module("registered",cfg["matrix_builder"])
    smooth=module("ramp_integrals",cfg["finite_ramp"])
    el,er,l,r,b,q,hk=old.wells(read(cfg["parent"]))
    phase=read(cfg["original_phase"])
    sheet=read(cfg["sheet_parameters"]); nx,ny=sheet["size"]; ns=nx*ny
    j=phase["tunnel_MHz"]*.0005; release=phase["time_ns"]
    vghz=sheet["interaction_over_h_GHz"]; omega=2*np.pi*vghz
    ix,iy=np.triu_indices(ns,1)
    occ=np.asarray([((ix==s)|(iy==s)).astype(float) for s in range(ns)])
    cross=abs((occ*l[:,0].conj())@l[:,1])
    occ_r=occ@abs(r[:,:4])**2
    col0=occ_r@np.array([1,1,-1,-1]);col1=occ_r@np.array([1,-1,-1,1])
    contrast=abs(abs(col0)-abs(col1))
    # Tie within double precision: choose the lowest site index.
    pick=lambda x:int(np.where(x>=max(x)-1e-10)[0][0])
    src,dst=pick(cross),pick(contrast)
    d=occ[src]; detect=r.conj().T@(occ[dst,:,None]*r)
    h=(l*(el/vghz))@l.conj().T
    beat=el[1]-el[0]
    transfers=[link(el,er,v,j,release) for v in (0,np.pi)]
    out={}
    for amp in cfg["startup_gate_over_V"]:
        t=cfg["ramp_ns"]
        st,err=smooth.ramp(l,h,d,d,0,amp,t,cfg["ramp_steps"],0,omega)
        w0,v=np.linalg.eigh(h+np.diag(amp*d))
        st=v@(np.exp(-1j*omega*cfg["hold_ns"]*w0)[:,None]*(v.conj().T@st))
        st,err2=smooth.ramp(st,h,d,d,amp,0,t,cfg["ramp_steps"],0,omega)
        gate=l.conj().T@st
        for temp in cfg["temperatures_K"]:
            thermal=np.exp(-(el-el[0])*hk/temp); thermal/=thermal.sum()
            rho=(gate*thermal)@gate.conj().T
            # For each bounded complex click, initial trace-norm error <= 2 ||delta U||.
            baseerr=2*(err+err2)
            row={"mean_prep_work_over_h_MHz":float((rho.diagonal().real-thermal)@el*1000),
                 "prepared_rho10_abs":float(abs(rho[1,0])),
                 "left_first_two_thermal_weight":float(sum(thermal[:2])),
                 "prepared_left_outside_first_two":float(1-sum(rho.diagonal()[:2].real)),
                 "two_ramps_complex_readout_bound":baseerr,"windows":{}}
            for tl,tr in cfg["wait_windows_ns"]:
                # Weight each binary event by exp(+2 pi i beat tau_left).
                lk=window(el[:,None]-el[None,:]-beat,tl,cfg["clock_tick_ns"])
                rk=window(er[:,None]-er[None,:],tr,cfg["clock_tick_ns"])
                modk=abs(lk*rho)
                rem=modk.copy();rem[1,0]=0.
                off=abs(detect.T*rk); np.fill_diagonal(off,0)
                wr=[]
                for trans in transfers:
                    a=abs(trans)
                    target=abs(rho[1,0]*np.sum(detect.diagonal()*trans[:,1]*trans[:,0].conj()))
                    nuisance_l=np.sum(detect.diagonal().real*np.sum((a@rem)*a,axis=1))
                    nuisance_r=np.sum(off*(a@modk@a.T))
                    allowance=nuisance_l+nuisance_r+baseerr
                    majorant=abs(lk)*(a.T@(abs(detect.T*rk)@a))
                    effect_bound=np.sqrt(majorant.sum(axis=0).max()*majorant.sum(axis=1).max())
                    # For the short unresolving window use the basis-independent propagator ceiling.
                    # Tiny splittings high in the spectator band need no eigenvector convention here.
                    if tl==cfg["wait_windows_ns"][0][0]:
                        effect_bound=np.sin(2*np.pi*j*release)**2
                    gate_action=omega*abs(amp)*(cfg["ramp_ns"]+cfg["hold_ns"])
                    # Subtract identity from the single-site projection, whose spectral width is 1.
                    prep=effect_bound*gate_action*cfg["startup_gate_fractional_area_error"]
                    wr.append({"target_modulus":float(target),
                               "left_alias_bound":float(nuisance_l),"right_coherence_bound":float(nuisance_r),
                               "tagged_effect_norm_bound":float(effect_bound),"prep_area_error_bound":float(prep),
                               "all_eigenphase_interval":[float(max(0,target-allowance)),float(min(1,target+allowance))]})
                ints=[w["all_eigenphase_interval"] for w in wr]
                separation=max(ints[0][0]-ints[1][1],ints[1][0]-ints[0][1])
                eps=cfg["fixed_component_halfwidth"]
                x=2*np.pi*j*release
                maxright=np.sin(x)**2
                # Common phase slip in the demodulating clock, integrated over commands.
                tag=np.pi*tl*cfg["tag_frequency_halfwidth_Hz"]*1e-9*maxright
                release_error=(x*cfg["release_fractional_tunnel_halfwidth"]+
                               np.pi*release*cfg["release_bias_halfwidth_MHz"]*.001)
                # Additive independent jitter, same law for all commands; diagonal right terms unchanged.
                phase_loss=(1-math.cos(2*np.pi*beat*cfg["independent_stationary_wait_jitter_halfwidth_ns"]))
                jit=max(w["target_modulus"] for w in wr)*phase_loss
                prep=max(w["prep_area_error_bound"] for w in wr)
                wr.append({"separation_with_sampling":float(separation-2*math.sqrt(2)*eps),
                           "halfwidth_from_frequency_calibration":float(tag),
                           "release_Duhamel_halfwidth":float(release_error),"target_loss_bound_from_jitter":float(jit),
                           "separation_with_registered_controls_and_sampling":
                               float(separation-2*(math.sqrt(2)*eps+tag+release_error+jit+prep))})
                row["windows"][f"{tl},{tr}"]=wr
            out[f"{amp},{temp}"]=row
    return {"source_site_xy":[src%nx,src//nx],"destination_site_xy":[dst%nx,dst//nx],
            "left_abs_gate_matrix_element_01":float(cross[src]),"right_clamped_site_occupancies":occ_r[dst].tolist(),
            "left_beat_MHz":float(beat*1000),"probes":out,
            "shots_suffice_single_modulus":math.ceil(2*math.log(4/cfg["family_failure"])/cfg["fixed_component_halfwidth"]**2)}

def matches(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(matches(i,j) for i,j in zip(a,b))
    if isinstance(a,(float,int)):return math.isclose(a,b,rel_tol=2e-5,abs_tol=2e-8)
    return a==b
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--check",action="store_true")
    args=cli.parse_args(); out=run(read("inputs.json"))
    if args.check:
        assert matches(out,read("results.json"))
        print("3796 finite electrostatic preparation and phase-independent local beat bounds reproduced")
    else:(HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
