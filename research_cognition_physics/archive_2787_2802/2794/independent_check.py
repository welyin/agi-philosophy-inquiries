"""Independent Gram integrals, CAR occupation matrices, and causal-readout separation."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def integral_one_minus_x_squared(n):
    return sum(F(2*math.comb(n,j)*(-1)**j,2*j+1) for j in range(n+1))


def run():
    cfg=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8-sig"))
    order=cfg["envelope_order"]
    norm=integral_one_minus_x_squared(2*order)
    grad=sum(F(2*math.comb(2*order-2,j)*(-1)**j,2*j+3) for j in range(2*order-1))
    grad *= (2*order)**2 / norm
    assert grad==F(205,19)
    wx=cfg["transverse_half_width_old"]
    cut=cfg["transverse_spacelike_cut_old"]
    overlap_floor=.5-2*cut/(wx*float(norm))
    xmax=2*cut/wx
    exact_tail=.5-sum(math.comb(2*order,j)*(-1)**j*xmax**(2*j+1)/(2*j+1)
                      for j in range(2*order+1))/float(norm)
    assert exact_tail>=overlap_floor
    # Two orthogonal CAR modes (remote g and orthogonal part of f); the
    # second flavour carries the complementary remote occupation.
    # Use the conservative admissible overlap, since the precise smooth cut is arbitrary.
    a=np.array([[0,1],[0,0]],complex)
    z=np.diag([1,-1])
    x=np.array([[0,1],[1,0]],complex)
    y=np.array([[0,-1j],[1j,0]],complex)
    af=math.sqrt(overlap_floor)*np.kron(a,np.eye(2))+math.sqrt(1-overlap_floor)*np.kron(z,a)
    B=af.T.conj()@af - np.eye(4)/2
    np.testing.assert_allclose(B@B,np.eye(4)/4,atol=1e-14)
    generator=np.kron(x,B)
    theta=cfg["integrated_angle"]
    U=math.cos(theta/2)*np.eye(8)-2j*math.sin(theta/2)*generator
    p=1/(1+math.exp(math.log(2)*3.2/2))
    outcomes=[]
    for occupied in (0,1):
        cov=np.kron(np.diag([1-occupied,occupied]),np.diag([.25,.75]))
        rho=np.kron(np.diag([1-p,p]),cov)
        end=U@rho@U.T.conj()
        cargo=np.trace(end.reshape(2,4,2,4),axis1=1,axis2=3)
        yprob=(1+np.trace(cargo@y).real)/2
        assert math.isclose(cargo[1,1].real,p+(1-2*p)*math.sin(theta/2)**2)
        outcomes.append(float(yprob))
    measured=abs(outcomes[1]-outcomes[0])
    assert math.isclose(measured,abs(1-2*p)*math.sin(theta)*overlap_floor)
    T=cfg["proper_half_window_old"]
    eta=cfg["lab_pulse_half_width_old"]
    S=cfg["old_time_per_proper_time_unit"]
    results=[]
    for fac in [2/3,1,1.5]:
        k=fac*2*math.pi/(math.log(2)/2)/S
        wz=1/(4*k)
        h=math.sqrt(1+float(grad)*(2/wx**2+1/wz**2))
        D=2*math.sinh(k*T)/k
        assert 2*D<cut and 2*eta<2*T/cfg["slices"]
        err_clock=theta*D*(cfg["program_position_sigma_old"]+
                             D/(2*cfg["program_clock_mass"]*cfg["program_position_sigma_old"]))/(2*eta**2)
        for gap in (2.,3.2):
            e=gap/S
            L=e/2+2*k*((1/k+wz)*h+.5)
            frozen=theta*L*T/3
            regional=theta*L*T/cfg["slices"]+theta*eta*(2*math.exp(k*T)*h+e/2)+err_clock+cfg["additional_typed_gate_and_readout_error"]
            assert regional<1e-4 and regional+frozen<.001
            row={"old_rate":k,"physical_gap":gap,"region_upper":regional,"frozen_upper":frozen}
            if gap==3.2:
                row["point_lower"]=measured/2-frozen
                assert row["point_lower"]>.05
            results.append(row)
    return {"gradient_norm_squared":str(grad),"spatial_overlap_lower":overlap_floor,
            "tail_from_polynomial":exact_tail,"y_two_input_probability_gap":measured,"six_windows":results}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=run()
    path=ROOT/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        def close(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x: close(x[k],y[k])
            elif isinstance(x,list):
                assert len(x)==len(y)
                for a,b in zip(x,y): close(a,b)
            elif isinstance(x,str):
                assert x==y
            else: np.testing.assert_allclose(x,y,rtol=1e-11,atol=1e-12)
        close(result,json.loads(path.read_text(encoding="utf-8")))
    print(json.dumps(result))
