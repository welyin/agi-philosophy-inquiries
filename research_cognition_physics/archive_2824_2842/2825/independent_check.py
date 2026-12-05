"""Five actual 1799 fit points, 75-digit relativistic energies, unitary PMNS evolution."""
import argparse
from decimal import Decimal as D, localcontext
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PI=D("3.141592653589793238462643383279502884197169399375105820974944592307816406")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pmns(row):
    _,amp13,s12sq,s23sq=row["low_ratio_A13_solar_atmospheric"]
    s13sq=(1-np.sqrt(1-amp13))/2
    s12,s13,s23=np.sqrt([s12sq,s13sq,s23sq])
    c12,c13,c23=np.sqrt([1-s12sq,1-s13sq,1-s23sq])
    phase=np.exp(1j*np.deg2rad(row["low"]["delta_deg"]))
    u=np.array([[c12*c13,s12*c13,s13/phase],
                [-s12*c23-c12*s23*s13*phase,c12*c23-s12*s23*s13*phase,s23*c13],
                [s12*s23-c12*c23*s13*phase,-c12*s23-s12*c23*s13*phase,c23*c13]])
    j=np.imag(u[0,0]*u[1,1]*u[0,1].conj()*u[1,0].conj())
    assert np.linalg.norm(u.conj().T@u-np.eye(3))<2e-15 and abs(j-row["low"]["J_CP"])<2e-14
    return u


def phases(mass_squared, n):
    with localcontext() as ctx:
        ctx.prec=75
        p=D(10)**9
        e=[(p*p+x).sqrt() for x in mass_squared]
        t=D(2)*PI*p*n/D("0.002509")
        return [(ej-e[0])*t for ej in e]


def asymmetry(u, ph):
    propagator=(u*np.exp(-1j*np.array(ph,dtype=float)))@u.conj().T
    p_forward, p_reverse=abs(propagator[1,0])**2,abs(propagator[0,1])**2
    return float(p_forward-p_reverse)


def evaluate():
    cfg=read(ROOT/"inputs.json")
    data=read(ROOT/cfg["points"])
    common=data["same_two_tensor_mixed_type_I_and_II"]
    extra=data["at_identical_signed_CP_and_identical_charged_and_oscillation_inputs"]
    eig={}; asym={}
    for name,row in {**common,**extra}.items():
        with localcontext() as ctx:
            ctx.prec=75
            masses=[D(str(x))**2 for x in row["low"]["masses_eV"]]
        u=pmns(row)
        eig[name]=masses
        asym[name]={}
        for n in (1,17):
            ph=phases(masses,n)
            observed=asymmetry(u,ph)
            conjugated=asymmetry(u.conj(),ph)
            majorana=u*np.exp(1j*np.array([0.13,0.52,-0.81]))
            assert abs(asymmetry(majorana,ph)-observed)<2e-15 and abs(observed+conjugated)<3e-15
            asym[name][n]=observed
    a,b=eig["smaller_mbb"],eig["larger_mbb"]
    with localcontext() as ctx:
        ctx.prec=75
        shift=b[0]-a[0]
        ideal_b=[m+shift for m in a]
        a_phase=phases(a,17)
        ideal_difference=max(abs(x-y) for x,y in zip(a_phase,phases(ideal_b,17)))
        actual_difference=max(abs(x-y) for x,y in zip(a_phase,phases(b,17)))
        limit=17*PI*abs(shift)/(2*(D(10)**9)**2)*(max(a)-min(a))/D("0.002509")
        assert 0 < ideal_difference <= limit and actual_difference > ideal_difference*100
        split_residual=max(abs((y-b[0])-(x-a[0])) for x,y in zip(a,b))
    p=0.2480507469686566
    material=0.001512
    thermal=abs(1-2*p)
    closest=min(abs(asym["delta_minus70"][17]-asym["delta_minus80"][17]),
                abs(asym["delta_minus70"][17]-asym["delta_minus60"][17]))
    gap=thermal*closest-2*(thermal*material+0.002)
    assert gap>0.0005
    assert abs(asym["larger_mbb"][17]-asym["smaller_mbb"][17]) < 1e-10
    return {"raw_forward_minus_reverse":asym,"same_cp_pair_17T_ideal_common_shift_phase":str(ideal_difference),
            "same_cp_pair_derivative_upper":str(limit),"same_cp_pair_actual_tabulated_phase_difference":str(actual_difference),
            "actual_tabulated_splitting_mismatch_eV2":str(split_residual),
            "same_cp_pair_mbb_difference_eV":extra["larger_mbb"]["low"]["mbb_eV"]-extra["smaller_mbb"]["low"]["mbb_eV"],
            "worst_warm_17T_8km_gap_using_rounded_material_upper":gap}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    out=json.dumps(evaluate(),ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if ap.parse_args().write:
        (ROOT/"independent_results.json").write_text(out,encoding="utf-8")
    print(out,end="")
