"""Flux radius, fermion spectrum, probe of the zero multiplet and subtracted thermal load."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SPHERE=math.sqrt(4*math.pi)


def background(n,q,g6):
    # All masses in units of M6; g6 is given in inverse units.
    radius=abs(n)/(2*g6)
    m4=SPHERE*radius
    g4=g6/(SPHERE*radius)
    charge=abs(q)*g4
    d=abs(n*q)
    assert np.isclose(radius*m4,abs(n)/(2*g4))
    assert np.isclose(radius**2,d/(2*SPHERE*charge))
    return dict(N=n,q=q,d=d,g6_M6=g6,g4=g4,charge=charge,R_M6=radius,R_M4=radius*m4,
                curvature_over_M6_squared=2/radius**2,magnetic_over_M6_squared=d/(2*radius**2),
                radion_over_M6=1/radius,first_tensor_over_M6=math.sqrt(2)/radius,
                first_charged_over_M6=math.sqrt(d+1)/radius,lambda6_over_M6_6=1/(2*radius**2))


def angular(d):
    x,w=np.polynomial.legendre.leggauss(28)
    j=(d-1)/2
    rows=[]
    total=np.zeros_like(x)
    for a in range(d):
        m=a-j
        density=d*math.comb(d-1,a)*((1+x)/2)**a*((1-x)/2)**(d-1-a)/2
        total+=density
        ev=np.array([np.dot(w,density*x**s) for s in (0,1,2)])
        np.testing.assert_allclose(ev,[1,m/(j+1),(2*m*m+j+1)/((j+1)*(2*j+3))],atol=1e-13)
        rows.append(dict(m=m,linear_probe=ev[1],quadratic_probe=ev[2]))
    np.testing.assert_allclose(total,d/2,atol=1e-13)
    return rows


def gas(d,tr,levels,xmax,order,u=0.):
    node,weight=np.polynomial.legendre.leggauss(order)
    x=(node+1)*xmax/2
    weight=weight*xmax/2*x*x/(2*math.pi**2)
    layer=np.arange(1,levels+1)
    y=np.exp(-2*u)*np.sqrt(layer*(layer+d))/tr
    energy=np.hypot(y[:,None],x)
    fermion=np.exp(-energy)
    degeneracy=4*(d+2*layer)
    p=degeneracy@(np.log1p(fermion)@weight)
    trace=degeneracy@((y[:,None]**2/energy*fermion/(1+fermion))@weight)
    zero=2*d*7*math.pi**2/720
    return float(p+zero),float(trace),zero


def thermal(config,radius):
    pmax=config["thermal_last_level"]
    xmax=config["momentum_cutoff_over_T"]
    charges=config["fermion_table"]["charge"]
    copies=np.abs(config["fermion_table"]["signed_six_dimensional_Weyl_multiplicity"])
    rows=[]
    for tr in config["heating_T_R"]:
        thermal_levels=[]
        tail=0.
        for d,c in zip(charges,copies):
            p,trace,zero=gas(d,tr,pmax,xmax,80)
            low_order=gas(d,tr,pmax,xmax,64)
            np.testing.assert_allclose([p,trace],low_order[:2],atol=3e-11)
            h=1e-5
            slope=(gas(d,tr,pmax,xmax,80,h)[0]-gas(d,tr,pmax,xmax,80,-h)[0])/(2*h)
            np.testing.assert_allclose(slope,2*trace,rtol=3e-7,atol=1e-10)
            z=math.exp(-1/(math.sqrt(2)*tr))
            first=pmax+1
            # sqrt(x^2+y^2)>=(x+y)/sqrt(2); y>=p/(TR).
            tower=8*math.sqrt(2)/math.pi**2*z**first*((d+2*first)/(1-z)+2*z/(1-z)**2)
            momentum=(sum(4*(d+2*n) for n in range(1,pmax+1))/(2*math.pi**2)
                      *math.exp(-xmax)*(xmax*xmax+2*xmax+2))
            tail+=c*(tower+momentum)
            thermal_levels.append(dict(charge=d,P_over_T4=p,trace_over_T4=trace,zero_P_over_T4=zero))
        full=np.array([[a[k] for k in ("P_over_T4","trace_over_T4","zero_P_over_T4")] for a in thermal_levels])
        p,trace,zero=copies@full
        m4=SPHERE*radius
        thermal_force=2*trace*(tr/radius)**4
        rows.append(dict(TR=tr,per_one_Weyl=thermal_levels,all_P_over_T4=p,all_P_over_zero=p/zero,
                         all_force_u_over_T4=2*trace,all_matter_linear_radius_shift_u=thermal_force/(4*m4*m4/radius**2),
                         all_truncation_pressure_bound_over_T4=tail))
    return rows


def calc(p):
    ref=p["reference_3535"]
    legacy=background(ref["N"],ref["charge_integer"],ref["g6_M6"])
    ex=p["controlled_example"]
    controlled=background(ex["N"],ex["charge_integer"],ex["N"]/(2*ex["R_M6"]))
    d=controlled["d"]
    e=p["fixed_charge_target"]
    targets=[]
    for n in p["comparison_degree"]:
        rr=math.sqrt(n/(2*SPHERE*e))
        targets.append(background(n,1,n/(2*rr)))
    rr=math.sqrt(d/(2*SPHERE*e))
    alternative=background(1,3,1/(2*rr))
    assert np.isclose(targets[1]["first_charged_over_M6"],alternative["first_charged_over_M6"])
    charges=np.array(p["fermion_table"]["charge"])
    counts=np.array(p["fermion_table"]["signed_six_dimensional_Weyl_multiplicity"])
    anomalies=[int(counts@charges**n) for n in (0,2,4)]
    assert anomalies==[0,0,0]
    dims=charges*ex["N"]
    # Dynkin index in normalization T(fundamental)=1/2.
    mixed=float(counts@(charges*dims*(dims*dims-1)/12))
    assert mixed==0
    return dict(reference=legacy,matched_charge_examples=targets,alternate_factorization=alternative,
                controlled=controlled,limiting_charged_gap_over_M6=math.sqrt(2*SPHERE*e),
                fixed_d_e_max_for_first_level_below_M6=d/(2*SPHERE*(d+1)),
                charge_ceilings_for_radius=[d/(2*SPHERE*l*l) for l in p["required_R_M6"]],
                low_energy_atomic_e=math.sqrt(4*math.pi/p["low_energy_atomic_alpha_inverse"]),
                angular_d3=angular(3),
                first_levels=[dict(p=k,mR=math.sqrt(k*(k+d)),multiplicity_per_sign=d+2*k,
                                  j=(d-1)/2+k) for k in range(1,5)],
                anomalies_traces=anomalies,mixed_4D_su2_u1=mixed,zero_4D_Weyl=int(abs(counts)@dims),
                beta_4D_U1=(2/3)*float(abs(counts)@(dims*charges**2)),
                thermal=thermal(p,controlled["R_M6"]))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=5e-9,abs_tol=1e-16),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calc(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_text(encoding="utf8")))
        print("3537: flux matching, SU(2) densities, anomaly sums and thermal/radion loads verified")
    else:
        path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
