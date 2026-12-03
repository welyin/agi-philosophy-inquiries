"""Local paid hops and alternating pinned spring releases on the same source layers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
N = P["ring_size"]
V = P["velocity"]
MASS = P["mass"]
ENERGY = MASS / np.sqrt(1 - V*V)
PRESSURE = ENERGY*V*V/2
GAIN = P["weak_gain"]


def integral_hops(delta):
    # Rightward packet counts across j -> j+1. The prescribed preparations admit zero mean.
    primitive = -np.cumsum(delta,dtype=int)
    hops = primitive - primitive.mean()
    assert np.max(abs(hops-np.rint(hops)))<1.e-10
    return np.rint(hops).astype(int)


def move_each(baseline, requested, link, quantum):
    counts = np.full(N,baseline)
    work = 0.
    nshots = 0
    for edge, signed in enumerate(integral_hops(requested)):
        direction = int(np.sign(signed))
        right = (edge+1)%N
        start,end = (edge,right) if direction>0 else (right,edge)
        for _ in range(abs(signed)):
            assert counts[start]>0
            counts[start]-=1
            counts[end]+=1
            before = link[edge]
            link[edge] -= direction*quantum
            work += (link[edge]**2-before**2)/2
            nshots+=1
            if quantum:
                assert np.max(abs(link-np.roll(link,1)-quantum*(counts-baseline)))<1.e-12
    assert np.array_equal(counts,baseline+requested)
    return counts,work,nshots


def settle(load):
    phi=np.zeros(N)
    captured=0.
    for _ in range(P["relax_sweeps"]):
        for parity in (1,0):
            sites=np.arange(1 if parity else 2,N,2)
            stops=(phi[(sites-1)%N]+phi[(sites+1)%N]+load[sites])/2
            captured+=np.sum((stops-phi[sites])**2)
            phi[sites]=stops
    residual=2*phi-np.roll(phi,1)-np.roll(phi,-1)-load
    assert np.max(abs(residual))<1.e-11
    energy=np.sum((phi-np.roll(phi,1))**2)/2
    assert abs(energy-captured)+abs(2*energy-load@phi)<1.e-11
    return phi,energy,captured


def source_trial(mode,arms):
    a,b=arms
    profile=np.rint(2*np.cos(2*np.pi*mode*np.arange(N)/N)).astype(int)
    assert np.max(abs(profile-2*np.cos(2*np.pi*mode*np.arange(N)/N)))<1.e-12
    nr=(8*a-20*b)*profile
    nm=3*b*profile
    link=np.zeros(N)
    rests,_,h0=move_each(P["base_rest"],nr,link,0.)
    movers,work,h1=move_each(P["base_quartets"],nm,link,GAIN*np.sqrt(2)*4*PRESSURE)
    rho=MASS*nr+4*ENERGY*nm
    pressure=4*PRESSURE*nm
    assert np.allclose(rho,8*MASS*a*profile)
    force=GAIN*(rho+2*pressure)/np.sqrt(2)
    phi,strain,heat=settle(force)
    flux_energy=link@link/2
    assert abs(work-flux_energy)<1.e-12 and abs(link.mean()) < 1.e-12
    lam=4*np.sin(np.pi*mode/N)**2
    pressure_unit=12*PRESSURE
    vector=np.array([8*MASS*a,pressure_unit*b])
    normalized=-2*(flux_energy-strain)*lam/(GAIN**2*(profile@profile))
    expected=.5*vector[0]**2+2*vector[0]*vector[1]
    assert abs(normalized-expected)<1.e-10
    # A genuine opposite-strain reference cohort cancels baseline load. Convexity bounds the
    # nonlinear-vs-linear minimum-energy shift by evaluating the remainder at the linear minimum.
    local_base=(rests+P["base_rest"])*MASS+4*(movers+P["base_quartets"])*ENERGY
    nonlinear_bound=(2*lam/(profile@profile))*np.sum(
        local_base*np.exp(np.sqrt(2)*GAIN*abs(phi))*phi**2)
    return {"signed_response":round(float(normalized),8),
            "nonlinear_response_error_bound":round(float(nonlinear_bound),9),
            "dynamic_hops_rest_quartets":[h0,h1],
            "link_work":round(float(work),12),"brake_energy":round(float(heat),12),
            "max_log_control": round(float(GAIN*max(abs(phi))/np.sqrt(2)),12)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    opts=ap.parse_args()
    phase_gap=ENERGY - np.sqrt(MASS**2+(ENERGY*V)**2*np.exp(-2*P["meter_log_scale"]))
    dt=np.pi/phase_gap
    assert abs(1+np.exp(1j*dt*phase_gap)) < 1.e-12
    rows={}
    for mode in P["fourier_indices"]:
        trials=[source_trial(mode,arms) for arms in P["draws"]]
        vals=[r["signed_response"] for r in trials]
        e,p=8*MASS,12*PRESSURE
        estimate=np.array([[vals[0]/e**2,(vals[2]-vals[3])/(4*e*p)],
                           [(vals[2]-vals[3])/(4*e*p),vals[1]/p**2]])
        assert np.max(abs(estimate-[[.5,1],[1,0]]))<1.e-10
        rows[str(mode)]={"trials":trials,"reconstructed_matrix":np.round(estimate,9).tolist()}
    output={"round":2664,"phase_tag_duration":round(float(dt),9),
            "meter_error_per_tag_bound":round(float(np.sin(P["meter_phase_error"]/2)**2),11),
            "single_mover_pressure":round(float(PRESSURE),10),"wave_modes":rows}
    blob=json.dumps(output,sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if opts.check:
        if json.loads(path.read_text(encoding="utf-8"))!=output:
            raise SystemExit("2664 replay differs")
    else:
        path.write_text(blob,encoding="utf-8")
    print("2664 main",hashlib.sha256(blob.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
