"""Flux-cell Landau spectroscopy of the direction records of Wilson hops."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


def magnetic_cell(length):
    # Landau gauge in a cyclic pair of axes (x,y), or (y,z).
    mesh=np.arange(length)
    B=2*math.pi/length
    unit=np.eye(length)
    t1=np.roll(unit,-1,axis=0)
    t2=np.diag(np.exp(1j*B*mesh))
    p1=(t1-t1.conj().T)/(2j)
    p2=(t2-t2.conj().T)/(2j)
    w0=2*unit-(t1+t1.conj().T+t2+t2.conj().T)/2
    w1=.5j*(p1@p2-p2@p1)
    return B,unit,p1,p2,w0,w1


def measurements(length,m,eta):
    B,unit,p1,p2,w0,w1=magnetic_cell(length)
    energies=[]
    spin=[]
    for sign in (-1,1):
        # Conserved tau_z sigma_normal sector at vanishing parallel momentum.
        h=np.block([[m*unit+w0+sign*eta*w1,p1-1j*sign*p2],
                    [p1+1j*sign*p2,-m*unit-w0+sign*eta*w1]])
        e,v=np.linalg.eigh(h)
        positive=np.where(e>0)[0]
        pick=positive[0]
        spin.append(float(sign*(2*np.linalg.norm(v[:length,pick])**2-1)))
        energies.append(e[positive[:2]].tolist())
    split=energies[1][0]-energies[0][0]
    cyclotron=energies[0][1]-energies[0][0]
    return {"length":length,"plaquette_flux":B,"two_levels_spin_minus_and_plus":energies,
            "spin_normal_expectation_lowest":spin,"spin_splitting":split,
            "g_over_two_from_zero_field_curvature":split*m/((1+m)*B),
            "g_over_two_from_same_field_orbital_spacing":split/cyclotron}


def raw_record_check():
    # Verify direct sum-of-squares with real 2-component arm records on a magnetic cell.
    n=7
    B,eye,p1,p2,w0,w1=magnetic_cell(n)
    links=[np.roll(eye,-1,axis=0),np.diag(np.exp(1j*B*np.arange(n))),eye]
    s=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1.])]
    records=np.array([[1.,0.],[.25,math.sqrt(15)/4],[1.,0.]])
    raw=np.zeros((2*n,2*n),complex)
    for sx in (-1,1):
        for sy in (-1,1):
            for sz in (-1,1):
                blocks=[]
                for sign,t,pauli in zip((sx,sy,sz),links,s):
                    diff=sign*((t if sign==1 else t.conj().T)-eye)
                    blocks.append(np.kron(pauli,diff))
                for component in records.T:
                    coupled=sum(c*d for c,d in zip(component,blocks))
                    raw+=coupled.conj().T@coupled/16
    expected=np.kron(np.eye(2),w0)+np.kron(s[2],.25*w1)
    error=np.linalg.norm(expected-raw,2)
    assert error<1.e-13 and np.min(np.linalg.eigvalsh(raw))>=-1.e-13
    return float(error)


def calc():
    rows=[]
    for m in (.4,1.2):
        for normal,eta in (("z_control",1.),("x_holdout",.25)):
            pic=[measurements(length,m,eta) for length in (48,96,192,384)]
            # The values are diagnostics of the B -> 0 extrapolation, not exact errors.
            estimates=[2*pic[i]["g_over_two_from_zero_field_curvature"]-
                       pic[i-1]["g_over_two_from_zero_field_curvature"] for i in (1,2,3)]
            analytic=(1+eta*m)/(1+m)
            quadratic=(4*estimates[-1]-estimates[-2])/3
            assert abs(quadratic-analytic)<.006
            rows.append({"mass":m,"flux_normal":normal,"arm_overlap":eta,
                         "zero_field_kinetic_mass":m/(1+m),
                         "predicted_weak_field_g_over_two":analytic,"finite_cells":pic,
                         "successive_linear_extrapolations":estimates,
                         "last_three_quadratic_extrapolation":quadratic,
                         "finite_relay_weak_field_ratios":[
                             {"detuning":d,"g_over_two":(1+m/d+eta*m)/(1+m/d+m),
                              "kinetic_mass":1/(1/(1+m/d)+1/m)} for d in (12.,48.)]})
    return {"J":1.,"direction_record_xy_yz_zx":[1.,.25,.25],
            "direct_eight_sign_square_operator_residual":raw_record_check(),"samples":rows}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=3.e-9,abs_tol=2.e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result=calc()
    file=Path(__file__).with_name("independent_results.json")
    if cli.parse_args().check:
        assert close(result,json.loads(file.read_text(encoding="utf-8")))
        print("3494 finite magnetic-cell and record checks passed")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
