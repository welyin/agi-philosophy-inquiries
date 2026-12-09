import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def weights(x):
    return np.array([-np.prod(x)/math.prod(v-w for w in x if w!=v) for v in x])


def integrate(m,x,order):
    u,w=np.polynomial.legendre.leggauss(order)
    u,w=(u+1)/2,w/2
    s=4*m*m/(1-u*u)
    k=np.prod(x/(s[:,None]+x),axis=1)
    jac=8*m*m*u/(1-u*u)**2
    rho2=s*s*u**5/(960*math.pi**2)
    rho0=m**4*u/(72*math.pi**2)
    return np.array([w@(jac*k*rho2),w@(jac*k*rho0)])


def evaluate(c):
    m=c["real_scalar_mass"]
    x=np.array(c["calibration_x"],dtype=float)
    held=np.array(c["held_out_x"],dtype=float)
    filt=weights(x)
    for degree in range(3):
        assert abs(filt@x**degree)<1e-12
    for s in (0.,0.2,1.,4.,14.):
        assert abs(filt@(1/(s+x))-np.prod(x/(s+x)))<2e-15

    I2,I0=integrate(m,x,80)
    np.testing.assert_allclose([I2,I0],integrate(m,x,48),atol=2e-16)
    hf,bf=c["calibration_H_B"]
    bm=math.sqrt(hf/(2*I2/3+I0))
    bl=bf/(bm*I2)
    def material(nodes):
        i,j=integrate(m,nodes,80)
        H=bm*bm*(2*i/3+j)
        B=bm*bl*i
        C=bl*bl*i
        return {"I2":i,"I0":j,"H":H,"B":B,"C":C,"R": B*B/(2*H*C),
                "slow_scalar_fraction": bm*bm*j/H}
    first=material(x)
    assert abs(first["C"]-(4/3+2*I0/I2))<1e-12
    lower=material(held)
    # For the same microscopic scalar demonstrate the subtracted dispersion
    # directly at individual nodes, using a common zero-momentum subtraction.
    def at_nodes(order):
        u,w=np.polynomial.legendre.leggauss(order)
        u,w=(1+u)/2,w/2
        s=4*m*m/(1-u*u)
        jac=8*m*m*u/(1-u*u)**2
        two=s*s*u**5/(960*math.pi**2)
        zero=m**4*u/(72*math.pi**2)
        sub=-x[None,:]**3/(s[:,None]**3*(s[:,None]+x[None,:]))
        return np.array([((w*jac)*rho)@sub for rho in
                         (bm*bm*(2*two/3+zero), bm*bl*two, bl*bl*two)])
    coeff=np.asarray(c["separate_local_polynomials_H_B_C"])
    poly=coeff@np.array([x**j for j in range(3)])
    np.testing.assert_allclose((at_nodes(80)+poly)@filt,[first[k] for k in ("H","B","C")],atol=5e-13)
    target=np.array(c["reference_massless_H_B_C"])
    raw=target[:,None]/x[None,:]+poly
    center=raw@filt
    np.testing.assert_allclose(center,target,atol=5e-14)
    error=sum(abs(filt))*np.array(c["absolute_error_per_raw_node_H_B_C"])+c["filtered_residual_error_H_B_C"]
    Hhi,Blo,Chi=center[0]+error[0],abs(center[1])-error[1],center[2]+error[2]
    Chi+=c["maximum_counter_beam_difference_norm_squared_over_four"]
    Rmin=max(0.,Blo)**2/(2*Hhi*Chi)
    f=max(0.,4*Rmin-3)
    # A one-dimensional massless and one-dimensional massive tensor attain
    # the photon lower bound; swapping the normalized source vectors attains the slow bound.
    fm=4*f/(3+f)
    joint=(math.sqrt(fm*f)+math.sqrt(3*(1-fm)*(1-f)/4))**2
    assert abs(joint-Rmin)<1e-13
    lattice=c["meyer_r0_units"]
    def glue(channel,label,norm):
        mass,dm=lattice["mass_"+channel]
        amp,da=lattice[label]
        term=lambda M,A: norm*A*A*np.prod(x/(x+M*M))
        return [term(mass,amp),term(mass+dm,amp-da),term(mass-dm,amp+da)]
    return {"weights":filt.tolist(),"point_error_amplification":sum(abs(filt)),
            "positive_scalar_composite":{"b_slow":bm,"b_light":bl,"calibration":first,"held_out":lower},
            "reference_raw_H_B_C":raw.tolist(),"error_after_filter_H_B_C":error.tolist(),
            "R_min_with_light_mismatch":Rmin,"both_individual_minimum_fractions":f,
            "saturating_pair_slow_light":[fm,f],
            "glueball_ground_poles_central_and_endpoint_ranges":{"I0_scalar":glue("S","s",1/9),
                                                                 "I2_tensor":glue("T","t",2)},
            "massive_only_minimum_C_given_H_B":2*bf*bf/(3*hf)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-16),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    out=HERE/"results.json"
    if args.check:
        compare(result,json.loads(out.read_bytes()))
        print("3317 positive composite source matrix and sharp bounds OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
