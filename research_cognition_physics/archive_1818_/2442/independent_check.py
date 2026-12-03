"""Finite inertia and an endpoint recoil register, checked in full invariant sectors."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
P = np.diag([1.,-1.])
R = (np.array([[0., np.sqrt(3)],[np.sqrt(3),0.]])-P)/2
Y = 1j*(P@R-R@P)/np.sqrt(3)


def unitary(h, t):
    e,u=np.linalg.eigh(h)
    return (u*np.exp(-1j*t*e))@u.conj().T


def sectors(kinetic_scale):
    bits=np.array([[(word>>i)&1 for i in range(3)] for word in range(8)])
    bare=np.zeros((16,16))
    # Covers every m accessed from the tested K=0,-1 sectors, including their return paths.
    m_values=(-1,0,1,2)
    extension=np.zeros((16*len(m_values),)*2)
    def energy(m):
        return kinetic_scale*(m*m+(1-m)**2)
    def sl(i):
        return slice(2*i,2*i+2)
    for n in range(8):
        for i,j,bond in ((0,1,I2),(1,2,R),(2,0,P)):
            if bits[n,i]==bits[n,j]:
                continue
            f=n^(1<<i)^(1<<j)
            bare[sl(f),sl(n)]=bond
            dm=int(bits[f,1]-bits[n,1])
            for k,m in enumerate(m_values):
                if m+dm in m_values:
                    new=m_values.index(m+dm)
                    extension[sl(8*new+f),sl(8*k+n)]=bond
    for k,m in enumerate(m_values):
        extension[16*k:16*(k+1),16*k:16*(k+1)]+=np.eye(16)*energy(m)
    exact={}
    for initial_offset in (-1,0):
        w=np.zeros((len(extension),16))
        for n in range(8):
            k=m_values.index(initial_offset+bits[n,1])
            w[sl(8*k+n),sl(n)]=I2
        effective=bare+np.diag(np.repeat([energy(initial_offset+a) for a in bits[:,1]],2))
        assert np.allclose(w.T@w,np.eye(16))
        assert np.allclose(extension@w,w@effective)
        exact[initial_offset]=effective
    return bare,extension,exact,bits


def trial(kinetic_scale,duration,excited,misprepare,sign):
    bare,full,blocks,bits=sectors(kinetic_scale)
    signed=(I2+sign*Y)/2
    us={k:unitary(val,duration) for k,val in blocks.items()}
    u=unitary(bare,duration)
    assert np.allclose(us[0],np.exp(-1j*duration*kinetic_scale)*u)
    weights=np.prod(np.where(bits,excited,1-excited),axis=1)
    snapshot=np.zeros((3,3))
    source_after=np.zeros((2,2),complex)
    energy_gain=0.
    losing_initial_one=0.
    for a,b in product(range(8),repeat=2):
        ni,nf=int(bits[a,1]),int(bits[b,1])
        start=0 if misprepare else ni
        k=start-ni
        sub=us[k][2*b:2*b+2,2*a:2*a+2]
        unnorm=weights[a]*(sub@signed@sub.conj().T)
        prob=np.trace(unnorm).real
        source_after+=unnorm
        finish=k+nf
        impulse=finish-start
        heat=nf-ni
        snapshot[heat+1,impulse+1]+=prob
        change=finish**2+(1-finish)**2-start**2-(1-start)**2
        energy_gain+=kinetic_scale*change*prob
        if ni==1 and nf==0:
            losing_initial_one+=prob
    assert np.allclose(snapshot,np.diag(np.diag(snapshot))) and np.isclose(snapshot.sum(),1)
    assert np.isclose(energy_gain,4*kinetic_scale*losing_initial_one if misprepare else 0)
    return {"heat_and_rotor_minus_zero_plus":np.round(np.diag(snapshot),10).tolist(),
            "mean_heat_gap_units":round(float(snapshot[2,2]-snapshot[0,0]),10),
            "retained_source_Y":round(float(np.trace(Y@source_after).real),10),
            "total_rotor_energy_gain_in_gamma":round(float(energy_gain),10)}


def compute():
    prior=json.loads((HERE.parent/"2440/independent_results.json").read_bytes())
    rows={}
    for wrong in (False,True):
        for direction in (1,-1):
            rows[f"{'common_zero' if wrong else 'record_matched'}_input_{direction}"]=trial(1.,.5,1/3,wrong,direction)
    signed=[row["signed_port1_each"][0] for row in prior["rows"][:2]]
    for direction,ref in zip((1,-1),signed):
        assert np.isclose(rows[f"record_matched_input_{direction}"]["mean_heat_gap_units"],ref)
    original=rows["record_matched_input_1"]["mean_heat_gap_units"]
    changed=rows["common_zero_input_1"]["mean_heat_gap_units"]
    assert abs(original-changed)>.001
    return {"round":2442,"times_gamma_over_hbar":.5,"kinetic_unit_in_gamma":1,
            "initial_independent_thermal_excitation":"1/3","angles_read_as_integers_m":True,
            "endpoint_history_counts":64,"per_registered_preparation":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(compute(),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    output=HERE/"independent_results.json"
    if args.check or output.exists():
        assert output.read_bytes()==data
    else:
        with output.open("xb") as stream:
            stream.write(data)
    print("2442 independent",hashlib.sha256(data).hexdigest()[:12])
