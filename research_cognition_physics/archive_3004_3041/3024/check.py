"""Follow the screened mode, the force on its support and a rate-sensitive countermodel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def spring(k, m, a, rate, extra):
    return k*k+(m*a)**2+extra*(rate/a)**2


def propagate(k,m,a1,T,extra,N):
    dt=T/N
    states=[np.eye(2)]
    for j in range(N):
        eta=(j+.5)*dt
        a=1+(a1-1)*math.sin(math.pi*eta/(2*T))**2
        rate=(a1-1)*math.pi/(2*T)*math.sin(math.pi*eta/T)
        w=math.sqrt(spring(k,m,a,rate,extra))
        c,s=math.cos(w*dt),math.sin(w*dt)
        step=np.array([[c,s/w],[-w*s,c]])
        states.append(step@states[-1])
    arr=np.stack(states)
    np.testing.assert_allclose(np.linalg.det(arr),1,atol=1e-12,rtol=1e-12)
    return arr


def energy_pressure(moment,a,k,m,length):
    # Coordinate quadratures and proper, separately calibrated work and length.
    q,p=moment[...,0,0],moment[...,1,1]
    E=((p+k*k*q)/a+a*m*m*q)/2
    P=((p+k*k*q)/a**2-m*m*q)/(2*length)
    return E,P


def coast(moment,k,m,a,length):
    W=math.hypot(k,m*a)
    # Average exactly over half a cycle of the final mode.
    q2=(moment[0,0]+moment[1,1]/W**2)/2
    p2=W*W*q2
    E,P=energy_pressure(np.diag([q2,p2]),a,k,m,length)
    np.testing.assert_allclose(P*length*a/E,(k/W)**2,atol=1e-14)
    return float(P)


def run_case(c, L, m, nbar, N, extra):
    a1,T=c["final_scale"],c["conformal_duration"]
    k=2*math.pi*c["mode_index"]/L
    wi,wf=math.hypot(k,m),math.hypot(k,m*a1)
    maps=propagate(k,m,a1,T,extra,N)
    a=1+(a1-1)*np.sin(np.linspace(0,math.pi/2,N+1))**2
    blank=np.diag([1/(2*wi),wi/2])
    # Subtract a blank subjected to the same stretch for each loaded clock phase.
    profiles={"empty":blank,"q_minus_blank":np.diag([2*nbar/wi,0.0]),
              "p_minus_blank":np.diag([0.0,2*nbar*wi]),
              "phase_average_minus_blank":np.diag([nbar/wi,nbar*wi])}
    report={}
    for name,M in profiles.items():
        moments=maps@M@maps.transpose(0,2,1)
        energies,force=energy_pressure(moments,a,k,m,L)
        integrated=-L*np.dot((force[:-1]+force[1:])/2,np.diff(a))
        final_number=energies[-1]*a1/wf-(.5 if name=="empty" else 0)
        row=dict(energy_start=float(energies[0]),energy_end=float(energies[-1]),
                 number_end=float(final_number), endpoint_energy_change=float(energies[-1]-energies[0]),
                 final_instant_pressure=float(force[-1]),final_halfcycle_pressure=coast(moments[-1],k,m,a1,L))
        if extra==0:
            row["integrated_strain_work"]=float(integrated)
            assert abs(integrated-row["endpoint_energy_change"])<.00002
        report[name]=row
    b=report["empty"]["number_end"]
    np.testing.assert_allclose(report["phase_average_minus_blank"]["number_end"],nbar*(1+2*b),atol=2e-12)
    np.testing.assert_allclose(report["p_minus_blank"]["energy_end"]+report["q_minus_blank"]["energy_end"],
                               2*report["phase_average_minus_blank"]["energy_end"],atol=2e-12)
    return report


def compute(c):
    src=json.loads((HERE/c["parent_calibration"]).read_bytes())
    pulse=json.loads((HERE/c["pulse_result"]).read_bytes())
    L=src["ring"]["length"]
    m=math.sqrt(src["synthetic_generator_for_code_verification_only"]["fermion_charge_squared_over_pi"])
    nbar=pulse["branches"][0]["number"]
    results={}
    for extra in (0,c["rate_control_competitor"]):
        prev=None
        for N in c["meshes"]:
            r=run_case(c,L,m,nbar,N,extra)
            if N==c["meshes"][-1]:
                change=max(abs(row[key]-prev[name][key]) for name,row in r.items() for key in row)
                assert change<.0001
            prev=r
        results[str(extra)]={"readouts":r,"last_mesh_max_change":change}
    uniform,pulsed=(results[str(j)]["readouts"] for j in (0,c["rate_control_competitor"]))
    separation=abs(uniform["q_minus_blank"]["energy_end"]-pulsed["q_minus_blank"]["energy_end"])
    phase_contrast=abs(uniform["q_minus_blank"]["energy_end"]-uniform["p_minus_blank"]["energy_end"])
    assert min(phase_contrast,separation)>2*c["readout_work_halfwidth"]
    return dict(reference_pulse_quanta=nbar,end_pressure_to_energy_ratio=float((2*math.pi/L)**2/
                ((2*math.pi/L)**2+(m*c["final_scale"])**2)),branches=results,
                phase_energy_contrast=phase_contrast,rate_coupling_energy_contrast=separation)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=ap.parse_args()
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    p=HERE/"results.json"
    if args.write:
        with p.open("x",encoding="utf8") as f:
            f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    else:
        compare(result,json.loads(p.read_bytes()))
        print("3024: Schwinger pulse, stretch work, occupation and mechanical pressure verified")
