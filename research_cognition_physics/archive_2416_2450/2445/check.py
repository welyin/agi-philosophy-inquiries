"""Push the measured three-port energy word through the frame and a separate retarded probe."""
import argparse
from hashlib import sha256
import json
from math import cos, log, pi, sqrt
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def disk(order, angular, radius):
    # Uniform disks integrated in the squared radius. Weights sum to one.
    x,w=np.polynomial.legendre.leggauss(order)
    radii=radius*np.sqrt((x+1)/2)
    phases=np.exp(2j*pi*(np.arange(angular)+.25)/angular)
    return (radii[:,None]*phases).flatten(),np.repeat(w/(2*angular),angular)


def mean_signal(c,cfg,order,angular):
    source,ws=disk(order,angular,cfg["physical_source_and_receiver_disk_radius_over_L0"])
    d=abs(cfg["physical_station_distance_over_L0"]+source[:,None]-source[None,:])
    weights=ws[:,None]*ws[None,:]
    x,w=np.polynomial.legendre.leggauss(order)
    times=cfg["gate_time_over_ti"]-(1+x)*cfg["force_duration_over_ti"]/2
    value=0.
    for t,weight in zip(times,w/2):
        inside=t*t-(d/c)**2
        response=np.zeros_like(d)
        mask=inside>0
        delay=np.sqrt(inside[mask])
        response[mask]=np.cos(cfg["onsite_frequency_times_ti_upper"]*delay)/(2*pi*delay)
        value+=weight*np.sum(weights*response)
    return value


def number(v):
    return round(float(v),10)+0.0


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    material=json.loads((HERE/cfg["area_inputs"]).read_bytes())
    frozen=json.loads((HERE/cfg["area_results"]).read_bytes())
    old=runpy.run_path(str(HERE/cfg["microscopic_transition_program"]))
    M=cfg["thermal_copies"]
    old_area=next(row for row in frozen["finite_area_calibrations"] if row["registered_thermal_copies"]==M)
    kappa=12*log(2)
    assert material["all_event_gap_slopes"]==[1,7,1]
    r,a=cfg["physical_station_distance_over_L0"],cfg["physical_source_and_receiver_disk_radius_over_L0"]
    t,dt=cfg["gate_time_over_ti"],cfg["gate_error_over_ti"]
    u=cfg["relative_speed_calibration_bound"]
    duration=cfg["force_duration_over_ti"]
    lower=cos(cfg["onsite_frequency_times_ti_upper"]*(t+dt))/(2*pi*(1+u)**2*(t+dt))
    assert lower>0
    events={}
    for dn in (-1,0,1):
        area=1-6*dn/(M*kappa*cfg["A0_over_Aunit"])
        if dn:
            assert abs(area-1-old_area["plus" if dn==1 else "minus"]["area_shift"])<1e-9
        speed=sqrt(area)
        start=(r-2*a)/(speed*(1+u))
        end=duration+(r+2*a)/(speed*(1-u))
        inside=end<t-dt
        outside=start>t+dt
        assert inside==(dn==-1) and outside==(dn!=-1)
        assert speed*(1+u)*(t+dt) < sqrt(area)/2-a
        first=mean_signal(speed,cfg,4,8)
        repeat=mean_signal(speed,cfg,8,20)
        assert abs(first-repeat)<2e-8
        assert repeat>=lower if inside else repeat==0
        # A volume-preserving shear should alter individual clock times without changing their product.
        Lx,Ly=speed*1.2,speed/1.2
        assert abs((Lx/speed)*(Ly/speed)-1)<1e-12
        events[str(dn)]={
            "A_over_A0":number(area),"c_over_L0_per_ti":number(speed),
            "external_point_arrival_over_ti":number(r/speed),
            "comoving_quarter_width_arrival_over_ti":number((sqrt(area)/4)/speed),
            "external_earliest_any_response_including_speed_errors":number(start),
            "external_latest_all_source_support_connected":number(end),
            "physical_front_area_over_A0":number(pi*(speed*t)**2),
            "front_fraction_of_current_area":number(pi*(speed*t)**2/area),
            "normalized_disk_and_pulse_response_nominal":number(repeat),
            "uniform_force_injected_energy_bound_over_Ms_L0_squared_per_ti_squared":
                number(cfg["impulse_over_Ms_L0_per_ti"]**2*area/(2*pi*a*a))}
    receipts=[]
    for s in (1,-1):
        rows=old["transitions"](material["pulse_time"],material["occupation"],s)
        by_dn={dn:sum(p for p,change in rows if change[1]==dn) for dn in (-1,0,1)}
        conditioned=by_dn[-1]
        old_row=next(b for b in frozen["old_heat_ledger_expanded"] if b["source_axis"]==s)
        assert abs(by_dn[1]-by_dn[-1]-old_row["mean_transfers"][1])<1e-9
        receipts.append({"prepared_thermal_source_axis":s,"Q1_over_gap_probabilities":
                         {str(d):number(w) for d,w in by_dn.items()},
                         "external_gate_response_given_sent_and_all_heat_starts":number(conditioned),
                         "joint_sent_and_gate_response_fair_send":number(conditioned/2)})
    return {"round":2445,"units":"L0=sqrt(A0), ti=sqrt(Ms/sigma_initial_word)",
            "source_normalization":"u times sigma_initial_word times ti divided by force impulse",
            "gate_including_timing_error":[t-dt,t+dt],"normalized_fast_signal_lower_bound":number(lower),
            "events":events,"all_source_directions":receipts}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    blob=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    dest=HERE/"results.json"
    if args.check or dest.exists():
        assert dest.read_bytes()==blob
    else:
        dest.write_bytes(blob)
    print("2445 primary",sha256(blob).hexdigest()[:12])
