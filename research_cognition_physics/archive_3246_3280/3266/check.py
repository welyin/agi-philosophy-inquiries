"""Predict a timelike photon pair from energy-changing scattering on the same Wilson material."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def load_kinematics(name):
    spec = importlib.util.spec_from_file_location("wilson_breit", HERE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def port(old, material, params, first, second):
    m,t,r = params
    qi,qf = 2*np.pi*np.array([first,second])/material["box_cells"]
    wi,wf = 2*material["photon_speed"] * np.sin(np.array([qi,qf])/2)
    transfer,nu = qi+qf,wi-wf
    def matter(k):
        return t*np.sin(k)*old.ALPHA[2]+(m+r*(1-np.cos(k)))*old.BETA
    def energy(k):
        return np.hypot(t*np.sin(k),m+r*(1-np.cos(k)))
    def residual(p):
        return energy(p+transfer)-energy(p)-nu
    p = -transfer/2
    if first != second:
        grid = np.linspace(p,p+np.pi,513)
        k = np.flatnonzero((residual(grid[:-1]) < 0) & (residual(grid[1:])>=0))[0]
        lo,hi=grid[k:k+2]
        for _ in range(62):
            mid=(lo+hi)/2
            if residual(mid)<0:
                lo=mid
            else:
                hi=mid
        p=(lo+hi)/2
    assert abs(residual(p))<2e-13
    ei,ui=old.bands(m,t,r,p)
    _,uf=old.bands(m,t,r,p+transfer)
    ui,uf=ui[:,2:],uf[:,2:]
    denominators=[(ei+wi)*old.I4-matter(p+qi),(ei-wf)*old.I4-matter(p+qf)]
    inverse=[np.linalg.inv(g) for g in denominators]
    def bare(j):
        op=t*t*(old.ALPHA[j]@inverse[0]@old.ALPHA[0]+old.ALPHA[0]@inverse[1]@old.ALPHA[j])
        if j==0:
            op+=r*old.BETA
        return uf.conj().T@op@ui
    d,b=bare(0)[0,0].real,bare(1)[0,0].imag
    slope=(wi*np.sin(qf)+wf*np.sin(qi))*(uf.conj().T@old.PSEUDO@ui)[0,0].imag
    np.testing.assert_allclose(bare(0),d*old.I2,atol=3e-13)
    np.testing.assert_allclose(bare(1),1j*b*old.Z,atol=3e-13)
    return {"modes":[first,second],"nu":nu,"lattice_K2":4*np.sin(transfer/2)**2,
            "matter_p_initial_final":[p,p+transfer],"D":d,"B":b,"S":slope,
            "min_virtual_detuning":min(np.min(abs(np.linalg.eigvalsh(g))) for g in denominators)}


def row(port):
    return np.array([1.,port["nu"]**2,port["lattice_K2"]])


def project(port, coeffs):
    return (port["B"] + port["S"]*(row(port)@coeffs))/port["D"]


def solve():
    inp=read("inputs.json")
    raw, first = read(inp["material"]), read(inp["first_calibration"])
    old=load_kinematics(inp["kinematic_routines"])
    m=raw["mass_rest_gap_half"]
    w=1-np.cos(raw["calibration_k_z"])
    a,b=np.linalg.solve(np.column_stack((2*w,w*w)),np.square(raw["calibration_positive_band_energies"])-m*m)
    r=(np.sqrt(m*m+4*(a+b))-m)/2
    params=(m,np.sqrt(a-m*r),r)
    j=first["calibration_mode"]
    ports=[port(old,raw,params,j,j)]
    data=[first["signed_calibration_ratio"]]
    widths=[first["absolute_ratio_width"]]
    for spec in inp["second_and_third_ports"]:
        ports.append(port(old,raw,params,spec["incoming"],spec["outgoing"]))
        data.append(spec["H"])
        widths.append(spec["absolute_width"])
    prev=read(inp["first_check"])["calibration"]
    np.testing.assert_allclose([ports[0][k] for k in ("D","B","S")],[prev[k] for k in ("D","B","S")])
    design=np.array([row(s) for s in ports])
    assert np.linalg.matrix_rank(design)==3
    def fit(H):
        values=[(s["D"]*v-s["B"])/s["S"] for s,v in zip(ports,H)]
        return np.linalg.solve(design,values)
    coeffs=fit(data)
    samples=[fit(np.array(data)+np.array(signs)*widths) for signs in itertools.product((-1,1),repeat=3)]
    low,high=np.min(samples,axis=0),np.max(samples,axis=0)
    def band(values):
        return [float(min(values)),float(max(values))]
    holdout=[]
    for pair in inp["holdouts"]:
        s=port(old,raw,params,*pair)
        holdout.append({"port":s,"H":project(s,coeffs),"H_interval":band([project(s,x) for x in samples])})
    q=2*np.pi*raw["photon_z_mode"]/raw["box_cells"]
    _,t,r=params
    energy=np.hypot(t*np.sin(q),m+r*(1-np.cos(q)))
    k=2*t**3*np.sin(q)/energy**2
    def pair_kernel(x):
        return k+2*m*np.sin(q)*(x[0]+4*m*m*x[1])
    pair_row = [1., 4*m*m, 0.]
    weights = np.linalg.solve(design.T, pair_row)
    k0=pair_kernel(coeffs)
    interval=band([pair_kernel(x) for x in samples])
    same_elastic=coeffs + [0,inp["extra_time_curvature_demo"],0]
    for j in range(1,30):
        s=port(old,raw,params,j,j)
        assert abs(project(s,same_elastic)-project(s,coeffs))<1e-12
    assert interval[0] > 0
    return {"calibration_ports":ports, "pair_interpolation_weights":weights.tolist(),
            "uniform_unmodelled_contact_error_multiplier":1+sum(abs(weights)), "coefficients_lambda_time_space":coeffs.tolist(),
            "coefficient_box_min_max":[low.tolist(),high.tolist()],
            "holdout":holdout,"pair_signed_kernel":k0,"pair_kernel_interval":interval,
            "pair_strength_over_minimal":(k0/k)**2,
            "pair_strength_interval_over_minimal": [(v/k)**2 for v in interval],
            "same_all_equal_energy_scattering_change_in_pair_strength":
                (pair_kernel(same_elastic)/k0)**2}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=1e-13)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    values=solve()
    dest=HERE/"results.json"
    if cli.parse_args().check:
        compare(values,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    print("3266: energy-changing recoil separates time and space response of a local two-photon term")
