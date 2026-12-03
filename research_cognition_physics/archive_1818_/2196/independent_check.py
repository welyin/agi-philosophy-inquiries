"""Carbon doublet plan. Published numbers are preparation inputs, not end-point spectra."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
INPUT=json.loads((HERE.parent/"2195"/"inputs.json").read_text(encoding="utf-8"))
Z=np.diag([1.,-1.])
I=np.eye(2)
NH=(np.eye(4)-np.kron(Z,I))/2
NC=(np.eye(4)-np.kron(I,Z))/2
ZZ=np.kron(Z,Z)
FIRST=np.diag([1,-1,0,0])
SECOND=np.diag([0,0,1,-1])


def mean(rho, op):
    return float(np.trace(rho@op).real)


def record(rho):
    return np.array([mean(rho, op) for op in [FIRST,SECOND]])


def results():
    a,b,real,imag=INPUT["printed_preparation_rows"]["correlated_pi"]
    j=INPUT["J_Hz"]
    h=INPUT["Planck_J_s"]
    # Laboratory values are approximate. No independent identity-fraction calibration.
    nu_c,nu_h=125e6,500e6
    rho=np.diag([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b]).astype(complex)
    rho[1,2],rho[2,1]=real+1j*imag,real-1j*imag
    lab=nu_c*NC+nu_h*NH+j*ZZ/4
    spectrum=lab.diagonal()
    e_up=spectrum[1]-spectrum[0]
    e_down=spectrum[3]-spectrum[2]
    assert np.isclose(e_down-e_up,j,rtol=0,atol=1e-7)
    baseline=record(rho)
    ideal={}
    for ms in [1.05,2.0,1000*math.atan2(-2*real,a-b)/(math.pi*j)]:
        angle=math.pi*j*ms/1000
        c,s=math.cos(angle),math.sin(angle)
        u=np.eye(4)
        u[1:3,1:3]=[[c,s],[-s,c]]
        end=u@rho@u.T
        q=mean(end-rho, NC)
        diff=record(end)-baseline
        assert np.allclose(diff,[-q,-q])
        if abs(q)<1e-12:
            q=0.
            diff[:]=0.
        ideal[format(ms,".8f")]={"two_carbon_line_changes":list(diff),"carbon_effective_heat_in_gaps":q}
    hidden=.03
    rates=hidden/np.array([end[0,0].real,end[3,3].real])
    stay=np.diag([math.sqrt(1-rates[0]),1,1,math.sqrt(1-rates[1])])
    up=np.zeros((4,4)); up[1,0]=math.sqrt(rates[0])
    down=np.zeros((4,4)); down[2,3]=math.sqrt(rates[1])
    ops=[stay,up,down]
    assert np.allclose(sum(k.T@k for k in ops),np.eye(4))
    alt=sum(k@end@k.T for k in ops)
    diff=alt-end
    assert np.allclose(diff,-hidden*ZZ)
    assert np.allclose([mean(diff,NH),mean(diff,NC)],[0,0])
    assert np.isclose(mean(diff,lab),-hidden*j,rtol=0,atol=1e-7)
    assert np.isclose(mean(diff,ZZ),np.diff(-record(diff))[0])
    # Free source/sink with one ready level and two different material energy offsets.
    b_energy=np.array([e_up,0,e_up+e_down])   # ready 0, less energy 1, more energy 2
    dilation=np.eye(12)
    for left,right,p in [(0,1*3+1,rates[0]),(3*3,2*3+2,rates[1])]:
        c,s=math.sqrt(1-p),math.sqrt(p)
        dilation[np.ix_([left,right],[left,right])]=[[c,-s],[s,c]]
    energies=(spectrum[:,None]+b_energy[None,:]).ravel()
    assert np.max(np.abs((energies[:,None]-energies[None,:])*dilation))<2e-7
    empty=np.diag([1.,0.,0.])
    output=dilation@np.kron(end,empty)@dilation.T
    assert np.allclose(np.trace(output.reshape(4,3,4,3),axis1=1,axis2=3),alt)
    return {"physical_gap_split_Hz_assuming_positive_J_and_ground_Z_plus":e_down-e_up,
            "initial_effective_carbon_doublet":list(baseline),"unfitted_predictions":ideal,
            "ratio_each_line_2ms_over_1p05":ideal["2.00000000"]["carbon_effective_heat_in_gaps"]/ideal["1.05000000"]["carbon_effective_heat_in_gaps"],
            "counterexample_equal_transfer_probability":hidden,"conditional_transfer_probabilities":list(rates),
            "alternative_carbon_lines_after_nominal_zero":list(record(alt)),
            "counterexample_carbon_lines_minus_ideal":list(record(diff)),
            "difference_of_two_line_changes":mean(diff,ZZ),
            "effective_spin_pair_native_J_energy_change_over_h_in_Hz":-hidden*j,
            "native_J_energy_change_J_per_effective_pair":-h*hidden*j,
            "per_line_change_error_target":0.02,"four_areas_error_if_each_raw_setting_normalized_to":.01,
            "actual_reference_processing":"Normalize each line gain, actual polarization needed for energy per molecule."}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,str):
        return x
    return float(format(x,".10g")) or 0.0


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(tidy(results()),sort_keys=True,indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==json.loads(data)
    else:
        target.write_text(data,encoding="utf-8")
    print("2196 carbon doublet PASS",hashlib.sha256(data.encode()).hexdigest()[:12])
