"""Spherical/hyperbolic heat kernels, independent sunset, mirror positivity and light probes."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
PI=math.pi


def quadrature(points, order):
    x,w=leggauss(order)
    vals, weights=[],[]
    for a,b in zip(points,points[1:]):
        vals.extend((a+b+(b-a)*x)/2)
        weights.extend((b-a)*w/2)
    return np.array(vals),np.array(weights)


def spatial_points(end,order):
    cuts=[0,.5,1.5,3,6,12,18,24]
    return quadrature([x for x in cuts if x<end]+[end],order)


def curved(radius,sign,s,ds,t,dt,order,tau,T0,J):
    cutoff=P["space_and_time_tail"]
    r,dr=spatial_points(min(cutoff,PI*radius) if sign>0 else cutoff,order)
    chi=r/radius
    if sign>0:
        n=np.arange(1,math.ceil(P["sphere_spectral_cut_in_gaussian_widths"]*radius/math.sqrt(tau))+1)
        spectrum=np.exp(-((n*n-1)/radius**2)[:,None]*s)/(2*PI**2*radius**3)
        coincident=n**2@spectrum
        # The kernel away from its source uses SU(2) characters.
        chars=n**2*np.sinc(chi[:,None]*n/PI)/np.sinc(chi/PI)[:,None]
        k3=chars@spectrum
        vol=4*PI*(radius*np.sin(chi))**2*dr
    else:
        coincident=np.exp(-s/radius**2)/(4*PI*s)**1.5
        k3=chi[:,None]/np.sinh(chi[:,None])*coincident*np.exp(-r[:,None]**2/(4*s))
        vol=4*PI*(radius*np.sinh(chi))**2*dr
    line=ds*np.exp(-s*P["m"]**2)/np.sqrt(4*PI*s)
    coincident_4=coincident@line
    free=-.5*P["N_real_total"]*(coincident@(line/s))
    propagator=(k3*line)@np.exp(-t[:,None]**2/(4*s)).T
    sunset=2*vol@(propagator**3)@dt
    # Covariant constant zero-mode response; residual of the flat tadpole subtraction is O(R^2).
    bridge=-2*(coincident_4-T0)**2*math.exp(-tau)
    interaction=coincident_4**2-2*sunset+(6*J-2*T0)*coincident_4+bridge
    return np.array([free,interaction])


def compute_at(tau,order):
    s,ds=quadrature([tau,1,2,4,8,16,32,P["proper_time_upper"]],order)
    t,dt=spatial_points(P["space_and_time_tail"],order)
    a,b=s[:,None],s[None,:]
    T0=ds@(np.exp(-s)/(4*PI*s)**2)
    J=ds@(np.exp(-a-b+a*b/(a+b))/(4*PI*(a+b))**2)@ds
    flat=-P["N_real_total"]/2*(ds@(np.exp(-s)/(4*PI*s)**2/s))
    slopes=[]
    for radius in P["curvature_radii"]:
        pos=curved(radius,1,s,ds,t,dt,order,tau,T0,J)
        neg=curved(radius,-1,s,ds,t,dt,order,tau,T0,J)
        slopes.append((pos-neg)*radius**2/12)
    coarse=(16*slopes[1]-slopes[0])/15
    refined=(16*slopes[2]-slopes[1])/15
    assert np.all(np.abs(refined/coarse-1)<4e-6)
    analytic=-P["N_real_total"]*T0/12
    assert abs(refined[0]/analytic-1)<3e-9
    cR=refined[0]+P["lambda_squared"]*refined[1]
    times=np.asarray(P["reflection_test_positive_times"])
    kernel=np.exp(-(times[:,None,None]+times[None,:,None])**2/(4*s))@(ds*np.exp(-s)/np.sqrt(4*PI*s))
    eig=np.linalg.eigvalsh(kernel)
    assert eig[0]<0<eig[1]
    return {"tau":tau,"free_flat_W_per_volume":flat,"C_free_spectral":refined[0],"C_free_flat_heat_check":analytic,
            "positive_minus_negative_curvature_slopes_free_and_interacting":np.array(slopes).tolist(),
            "C_interacting_per_lambda_squared":refined[1],"C_total":cR,"G_eff":-1/(16*PI*cR),
            "OS_two_time_eigenvalues":eig.tolist(),"OS_two_time_determinant":np.linalg.det(kernel)}


def polarization():
    records=[]
    incoming=np.array([0.,0.,1.])
    pol_i=np.array([[1.,0,0],[0,1.,0]])
    for angle in P["light_scattering_angles"]:
        c,s=math.cos(angle),math.sin(angle)
        outgoing=np.array([s,0,c])
        pol_f=np.array([[c,0,-s],[0,1.,0]])
        # Maxwell energy density matrix element, with E'=E, normalized to its forward value.
        form=(pol_f@pol_i.T+np.cross(outgoing,pol_f)@np.cross(incoming,pol_i).T)/2
        assert np.allclose(form,np.eye(2)*(1+c)/2)
        records.append({"angle_radians":angle,"normalized_energy_transition":form.tolist()})
    return records


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.9g}")


def calculate():
    assert P["m"]==1
    data=[]
    for tau in P["proper_times"]:
        low,high=[compute_at(tau,n) for n in P["panel_gauss_orders"]]
        for key in ("C_free_spectral","C_interacting_per_lambda_squared","OS_two_time_determinant"):
            assert abs(low[key]/high[key]-1)<1e-6
        data.append(high)
    return {"vacuum_and_curvature":data,"two_transverse_photon_polarizations":polarization(),
            "timelike_angle_over_Newton_at_v":[1+v*v for v in P["massive_probe_speeds"]],
            "light_angle_over_Newton_at_c":2.}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    report=rounded(calculate())
    dest=HERE/"independent_results.json"
    if args.check:
        def same(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a,list):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return math.isclose(a,b,abs_tol=1e-14,rel_tol=1e-7)
        assert same(report,json.loads(dest.read_text(encoding="utf-8")))
        print("3316 independent curved spectrum, sunset, polarization and OS checks passed")
    else:
        dest.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
