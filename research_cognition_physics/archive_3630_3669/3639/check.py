"""Two-window current extrapolation, scalar absorption deficits, and direct held-out pulses."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE=Path(__file__).resolve().parent
CFG=json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))
A,B=CFG["two_band_centres"]
IA,IB=CFG["site_pair"]


def fourier(n):
    j=np.arange(n)
    return np.exp(2j*math.pi*np.outer(j,j)/n)/math.sqrt(n)


def satellite_sample():
    U=fourier(5)
    H=np.zeros((6,6),complex)
    H[:5,:5]=(U*np.asarray(CFG["ring_mode_energies_by_k"]))@U.conj().T
    H[5,5]=CFG["satellite_energy"]
    H[0,5]=CFG["satellite_bond_0"]
    H[1,5]=CFG["satellite_bond_1"]*np.exp(1j*CFG["satellite_bond_1_phase"])
    H[5,:5]=H[:5,5].conj()
    return H


def triangle_sample(j):
    scale=2*(B-A)*math.sin(2*math.pi/3)/9
    theta=.5*math.acos(j/scale)
    c,s=math.cos(theta),math.sin(theta)
    D=np.array([[c,s,0],[-s,c,0],[0,0,1.]])@fourier(3)
    return (D*np.array([0.,A,B]))@D.conj().T,theta


def spectrum(H):
    E,V=np.linalg.eigh(H)
    g=V[:,0]
    j=float(2*(g[IA].conj()*H[IA,IB]*g[IB]).imag)
    u=V[:,1:].conj().T[:,IA]*g[IA]
    v=V[:,1:].conj().T[:,IB]*g[IB]
    gaps=E[1:]-E[0]
    y=(u.conj()*v).imag
    np.testing.assert_allclose([y.sum(),gaps@y],[0.,j/2],atol=2e-14)
    return E,V,j,gaps,y,np.stack([abs(u)**2,abs(v)**2])


def pulse(H,g,t,bias):
    ret=0.
    for read,push,order in [(IA,IB,1),(IB,IA,-1)]:
        for s in [1,-1]:
            loaded=H.copy()
            loaded[push,push]+=s*bias
            e,v=np.linalg.eigh(loaded)
            psi=v@(np.exp(-1j*t*e)*(v.conj().T@g))
            ret+=order*s*abs(psi[read])**2/(2*bias)
    return float(ret)


def geometric_loop(H,d):
    states=[]
    for x,y in [(0.,0.),(d,0.),(d,d),(0.,d)]:
        t=H.copy()
        t[IA,IA]+=x
        t[IB,IB]+=y
        states.append(np.linalg.eigh(t)[1][:,0])
    # The product of <next|previous> has phase -2 Im Gamma times oriented area.
    product=np.prod([np.vdot(states[(i+1)%4],w) for i,w in enumerate(states)])
    return float(-np.angle(product)/(d*d)),float(abs(product)**2)


def certificate(H,E,V,gaps,diag):
    mask=np.zeros(len(gaps),bool)
    measured_band_bounds=[]
    for centre,width in zip([A,B],CFG["two_band_halfwidths"]):
        selected=abs(gaps-centre)<=width
        mask|=selected
        measured_band_bounds.append(float(np.sqrt(np.prod(diag[:,selected].sum(axis=1)))))
    p=abs(V[[IA,IB],0])**2
    total0=p*(1-p)
    total1=p*(H.diagonal()[[IA,IB]].real-E[0])
    np.testing.assert_allclose(total0,diag.sum(axis=1),atol=1e-14)
    np.testing.assert_allclose(total1,diag@gaps,atol=1e-14)
    kick=CFG["finite_local_phase_kick"]
    ka=[]
    for i,site in enumerate([IA,IB]):
        kicked=V[:,0].copy()
        kicked[site]*=np.exp(1j*kick)
        work=float(np.vdot(kicked,(H-E[0]*np.eye(len(E)))@kicked).real)
        excited=float(1-abs(np.vdot(V[:,0],kicked))**2)
        factor=2*(1-math.cos(kick))
        np.testing.assert_allclose([excited,work],factor*np.array([total0[i],total1[i]]),atol=1e-14)
        ka.append({"site":site,"excitation_probability":excited,"total_work":work})
    f=CFG["lower_band_strength_fraction"]
    residual0=total0-f*diag[:,mask].sum(axis=1)
    residual1=total1-f*(diag[:,mask]@gaps[mask])
    return {"ground_site_populations":p.tolist(),"finite_kick_budget_check":ka,"scalar_total_zero":total0.tolist(),
            "scalar_total_first":total1.tolist(),"band_cross_weight_upper":measured_band_bounds,
            "scalar_outside_zero_upper":residual0.tolist(),"scalar_outside_first_upper":residual1.tolist(),
            "outside_cross_zero_upper":float(np.sqrt(np.prod(residual0))),
            "outside_cross_first_upper":float(np.sqrt(np.prod(residual1)))}


def predict(t,j,c):
    low=CFG["certified_global_lower_gap"]
    if t is None:
        f=lambda x:2/np.asarray(x)**2
        sup=2/low**2
    else:
        f=lambda x:4*t*np.sinc(np.asarray(x)*t/math.pi)
        sup=4*abs(t)
    slope=float((f(B)-f(A))/(B-A))
    intercept=float(f(A)-A*slope)
    inner=0.
    for centre,width,weight in zip([A,B],CFG["two_band_halfwidths"],c["band_cross_weight_upper"]):
        # Bound the entire chord-remainder interval by Taylor's theorem.
        if t is None:
            deriv=-4/centre**3
            second=12/(centre-width)**4
        else:
            deriv=4*(t*centre*math.cos(t*centre)-math.sin(t*centre))/centre**2
            second=4*t**3/3  # f(x)=4 int_0^t cos(sx) ds.
        inner+=weight*(abs(deriv-slope)*width+second*width**2/2)
    out0=(sup+abs(intercept))*c["outside_cross_zero_upper"]
    out1=abs(slope)*c["outside_cross_first_upper"]
    current=abs(slope)*CFG["local_current_absolute_uncertainty"]/2
    centre=float(slope*j/2)
    total=inner+out0+out1+current
    return {"centre":centre,"radius":float(total),"inner":float(inner),"outside_zero":float(out0),
            "outside_first":float(out1),"current":float(current),"interval":[centre-total,centre+total]},f


def sample(H,tag):
    e,v,j,gaps,y,diag=spectrum(H)
    c=certificate(H,e,v,gaps,diag)
    tests=[]
    for t in [None]+CFG["holdout_times"]:
        pred,f=predict(t,j,c)
        actual=float(f(gaps)@y)
        assert abs(actual-pred["centre"])<pred["radius"]
        if t is None:
            raw1,survival=geometric_loop(H,CFG["geometric_bias_step"])
            raw2,_=geometric_loop(H,CFG["geometric_bias_step"]/2)
            read=2*raw2-raw1
            assert abs(read-actual)<1e-6
            operational={"loop_squared_amplitude":survival,"loop_response_two_size_extrapolation":read}
        else:
            d=CFG["finite_amplitude_step"]
            read=pulse(H,v[:,0],t,d)
            bound=2*(math.sinh(2*d*t)-2*d*t)/d
            assert abs(read-actual)<bound
            operational={"finite_step_asymmetry":read,"finite_step_extra_bound":bound}
        tests.append({"time":t,"prediction":pred,"held_out_linear_response":actual,**operational})
    return {"sample":tag,"gaps":gaps.tolist(),"signed_bond_current":j,"individual_signed_weights_for_audit":y.tolist(),
            "lower_gap_verified":bool(min(gaps)>CFG["certified_global_lower_gap"]),"certificate":c,
            "holdouts":tests}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if a is None or isinstance(a,str): return a==b
    return bool(np.isclose(a,b,atol=3e-8,rtol=2e-8))


if __name__=="__main__":
    six=satellite_sample()
    tri,theta=triangle_sample(spectrum(six)[2])
    rows=[sample(tri,"three physical sites"),sample(six,"five-site ring and peripheral orbital")]
    np.testing.assert_allclose(rows[0]["signed_bond_current"],rows[1]["signed_bond_current"],atol=1e-14)
    data={"triangle_bond_calibration_angle":theta,"samples":rows}
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output=BASE/"results.json"
    if parser.parse_args().check:
        assert equal(data,json.loads(output.read_text(encoding="utf-8")))
        print("3639 OK: two moments, physical tail budgets, independent geometry and finite-time pulses")
    else:
        output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
