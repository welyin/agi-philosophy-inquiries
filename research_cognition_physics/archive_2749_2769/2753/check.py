"""A finite retarded-time receiver of radiation produced by registered inertial tracks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def integrate(values,times):
    return np.sum((values[:-1]+values[1:])*np.diff(times)/2)


def branch(pair, mass, weights, z):
    result=[]
    for velocity_sign, weight in zip((1,-1),weights):
        xyz=velocity_sign*np.array(pair)
        energy=np.sqrt(mass**2+xyz @ xyz)
        attenuation=1-xyz[2]/energy
        transverse=-(xyz[0]+1j*xyz[1])/np.sqrt(2)+z*energy*attenuation
        local=weight*transverse**2/energy
        result.append((attenuation,local))
    return result


def measure(data,z,U,offset):
    b=data["half_collision_time"]
    freq=(2*np.pi*data["harmonic"]+offset)/U
    legs=[branch(data[key],data["mass"],data["weights"],z)
          for key in ("spatial_in","spatial_out")]
    jm,jp=[sum(load/atten for atten,load in grouping) for grouping in legs]
    weighted=0j
    n=data["quadrature_points"]
    for index,group in enumerate(legs):
        ends=(-b-U,-b) if index==0 else (b,b+U)
        for atten,load in group:
            clocks=np.linspace(ends[0]/atten,ends[1]/atten,n)
            u=atten*clocks
            gate=np.clip((U+b-abs(u))/U,0,1)
            weighted+=integrate(load*gate*np.exp(1j*freq*u),clocks)
    bump=complex(*data["transient"])
    core=0j
    for sign,step in ((-1,jm),(1,jp)):
        u=np.linspace(-b,0,n) if sign==-1 else np.linspace(0,b,n)
        extra=bump*(1-(u/b)**2)
        weighted+=integrate((step+extra)*np.exp(1j*freq*u),u)
        core+=integrate(extra*np.exp(1j*freq*u),u)
    receipt=-1j*freq*weighted
    expected=jp-jm
    sinc=np.sinc(freq*U/(2*np.pi))
    correction=sinc*(jm*np.exp(-1j*freq*(b+U/2))-jp*np.exp(1j*freq*(b+U/2)))
    assert abs(receipt-expected-correction+1j*freq*core)<1e-7
    bound=abs(sinc)*(abs(jm)+abs(jp))+freq*abs(bump)*4*b/3
    assert abs(receipt-expected)<=bound+1e-7
    return {"z":z,"U":U,"cycle_offset":offset,
            "leading_real_imag":np.round([expected.real,expected.imag],8).tolist(),
            "window_error":round(float(abs(receipt-expected)),8),
            "registered_bound":round(float(bound),8)}


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    rows=[measure(data,z,U,off) for z in (0,.25) for U in data["tapers"]
          for off in data["frequency_offsets"]]
    aligned=[r["window_error"] for r in rows if r["z"]==0 and r["cycle_offset"]==0]
    assert aligned[0]>aligned[1]>aligned[2]
    return {"round":2753,"receipts":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2753 main",hashlib.sha256(payload).hexdigest()[:12])
