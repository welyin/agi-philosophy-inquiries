"""Exchange between physically resolved oscillator quadrupoles from a single two-body potential."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np


HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def fmt(x):
    return float(f"{float(x):.10g}")


def analytic(u, length, width, r, z):
    a=length**2+width**2/2
    scale=u*math.exp(-r*r/(2*length**2))*width**4*length**2/(16*a**3)*math.exp(-z/2)
    return scale*np.array([[(z-2)**2,0,z*z-6*z],[0,4*(1-z),0],[z*z-6*z,0,z*z-8*z+8]])


def coordinate_quadrature(order,u,length,width,r,b):
    x,w=np.polynomial.hermite.hermgauss(order)
    x=x*math.sqrt(2)
    gx,gy=np.meshgrid(x,x,indexing="ij")
    x1,y1=gx.ravel(),gy.ravel()
    w2=np.outer(w,w).ravel()/math.pi
    packet=np.stack(((x1*x1-y1*y1)/2,x1*y1,(x1*x1+y1*y1-2)/2),axis=1)
    np.testing.assert_allclose(packet.T@(w2[:,None]*packet),np.eye(3),atol=1e-13)
    real_potential=np.zeros((len(x1),len(x1)))
    for sign_a in (-1,1):
        for sign_b in (-1,1):
            dx=b+(sign_a*x1[:,None]-sign_b*x1[None,:])*width/2
            dy=(sign_a*y1[:,None]-sign_b*y1[None,:])*width/2
            real_potential+=u*np.exp(-(r*r+dx*dx+dy*dy)/(2*length**2))
    weighted=w2[:,None]*packet
    exchange=weighted.T@real_potential@weighted
    local=packet.T@(weighted*(real_potential@w2)[:,None])
    return exchange,local


def run():
    cfg=read("inputs.json")
    phys=read(cfg["material"])
    close=lambda x,y:np.testing.assert_allclose(x,y,atol=4e-13,rtol=1e-8)
    close(phys["quadrupole_transition_matrix_in_hbar_over_omega"],np.eye(2))
    q=cfg["local_zero_point_rms"]
    length=cfg["range_in_zero_point_rms"]*q
    u=cfg["four_identical_pair_amplitude_in_paid_gap"]
    a=length*length+q*q/2
    rows=[]
    for r0 in cfg["axial_distances_over_range"]:
        r=r0*length
        v=u*math.exp(-(r/length)**2/2)
        assert 4*v<1
        h=analytic(u,length,q,r,0)[0,0]
        shift_error=4*v*v/(1-4*v)
        splitting_error=shift_error/2
        low_tilt=2*v/(1-4*v)
        tau=math.pi/(2*h)
        return_bound=(math.cos(tau*splitting_error)-2*low_tilt**2)**2
        blind_bound=(tau*splitting_error+2*low_tilt**2)**2
        offsets=[]
        for z in cfg["lateral_z_values"]:
            exact=analytic(u,length,q,r,z)
            errors=[]
            for order in cfg["direct_gauss_hermite_orders"]:
                transfer,local=coordinate_quadrature(order,u,length,q,r,math.sqrt(a*z))
                errors.append(np.max(abs(transfer-exact)))
                close(local[1,[0,2]],0.)
                if z==0:
                    close(local[0,0],local[1,1])
                    close(local[[0,1],2],0.)
            np.testing.assert_allclose(exact,transfer,atol=2e-14,rtol=4e-11)
            offsets.append({"b_squared_over_A":z,"bare_transfer_over_on_axis_quadrupole":
                [[fmt(t/h) for t in row] for row in exact],"quadrature_abs_errors_in_paid_gap":list(map(fmt,errors))})
        rows.append({"R_over_L":r0,"positive_pair_supremum_in_gap":fmt(v),"axial_h_over_paid_gap":fmt(h),
             "max_exact_h_error_in_gap_axial_or_odd_cross":fmt(splitting_error),
             "nominal_swap_time_in_hbar_over_paid_gap":fmt(tau),"axial_swap_population_guarantee":fmt(return_bound),
             "blind_cross_population_upper_at_same_duration":fmt(blind_bound),"offsets":offsets})
    old=float(read(cfg["previous_chain_assumptions"])["hopping_in_gap_units"])
    ztol=(1+cfg["lateral_position_error_over_sqrt_A"])**2-1
    return {"round":2330,"paid_gap_in_original_Delta":phys["paid_gap_in_original_Delta"],
        "one_pair_force_strength_over_paid_gap":u,"max_h_over_axial_pair_scale":fmt(4/27),
        "old_chain_h_over_paid_gap":old,"minimum_pair_scale_to_reach_old_h_at_first_order":fmt(old*27/4),
        "two_distances_axial_transfer_ratio":fmt(rows[1]["axial_h_over_paid_gap"]/rows[0]["axial_h_over_paid_gap"]),
        "blind_cross_max_ratio_from_one_percent_geometric_offset_alone":fmt(ztol*math.exp(-(1-ztol)/2)),
        "distance_rows":rows,"conditional_only":True,"measured_gravity":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("2330 result mismatch")
    else:
        with path.open("xb") as target:
            target.write(data)
    print("2330",sha256(data).hexdigest()[:12])
