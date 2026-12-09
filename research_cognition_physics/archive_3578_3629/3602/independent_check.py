"""Signed area current of four movable orbital ports on the same Gaussian links."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
TAU=.2
T=.003
BIAS=np.pi/2
STANDING_AMPLITUDE=.12


def cold_ring(weights,bias,extra=None):
    phases=np.full(4,bias/4)
    if extra is not None:
        phases+=extra
    h=np.zeros((4,4),complex)
    derivatives=[]
    for j,t in enumerate([weights[0],weights[1]]*2):
        nxt=(j+1)%4
        hop=-t*np.exp(1j*phases[j])
        h[nxt,j]=hop
        h[j,nxt]=hop.conjugate()
        op=np.zeros_like(h)
        op[nxt,j]=1j*hop
        op[j,nxt]=op[nxt,j].conjugate()
        derivatives.append(op)
    return h,derivatives


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    field=json.loads((HERE/cfg["base_field"]).read_text(encoding="utf8"))
    gamma=np.array(field["gamma"])
    electric=np.array(field["electric_coefficients"])
    shape=tuple(cfg["cells"])
    vol=np.prod(shape)
    charge=cfg["charge"]
    mesh=np.stack(np.meshgrid(*[2*np.pi*np.fft.fftfreq(n) for n in shape],indexing="ij"),-1).reshape(-1,3)[1:]
    cov=np.zeros(3)
    area_var=0.
    impulse_sum=0.
    for start in range(0,len(mesh),8192):
        k=mesh[start:start+8192]
        b=2*gamma*np.sin(k/2)
        omega=np.linalg.norm(b,axis=1)
        n=b/omega[:,None]
        cov+=np.sum(electric*(1-n**2)/(2*vol*omega[:,None]),axis=0)
        f=np.zeros_like(k,dtype=complex)
        f[:,0]=-np.exp(-.5j*k[:,0])*np.expm1(-1j*k[:,1])
        f[:,1]=np.exp(-.5j*k[:,1])*np.expm1(-1j*k[:,0])
        p=f*np.sqrt(electric)
        longitudinal=(n*p).sum(axis=1)
        assert np.max(abs(longitudinal))<3e-12  # imported 3594 parameters are rounded
        p-=n*longitudinal[:,None]
        power=np.sum(abs(p)**2,axis=1)/(2*vol*omega)
        area_var+=sum(power)
        impulse_sum+=sum(power*np.sinc(omega*T/(2*np.pi))**2)
    internal=TAU*np.exp(-charge**2*cov[:2]/2)
    elastic=cfg["elastic_scale"]*gamma**2
    bare=elastic*np.exp(charge**2*cov/2)
    remainder=.5*((2*TAU+2*sum(bare))*T)**2
    sectors=[]
    for bias in [-BIAS,0.,BIAS]:
        matrix,derivatives=cold_ring(internal,bias)
        e,v=np.linalg.eigh(matrix)
        initial=v[:,0]
        on_bonds=np.array([np.vdot(initial,j@initial).real for j in derivatives])
        current=internal.prod()*np.sin(bias/2)/(2*np.sqrt(internal@internal+2*internal.prod()*np.cos(bias/2)))
        np.testing.assert_allclose(on_bonds,current,atol=3e-15)
        amp=abs(charge*current)*T*np.sqrt(impulse_sum)
        modes=[]
        for w in cfg["winding_orders"]:
            k=2*np.pi*w/shape[0]
            omega=2*gamma[0]*np.sin(k/2)
            reduced=2*np.sqrt(electric[1])*abs(current)*abs(np.sin(k/2))
            wave_phase=charge*STANDING_AMPLITUDE*np.sin(k/2)
            extra=np.array([0.,wave_phase,0.,wave_phase])
            hp=cold_ring(internal,bias,extra)[0]
            hm=cold_ring(internal,bias,-extra)[0]
            odd_work=np.vdot(initial,(hp-hm)@initial).real
            assert abs(odd_work-4*current*np.sin(wave_phase))<1e-13
            modes.append({"winding_x":w,"reduced_transverse_magnitude":reduced,
                          "y_mode_V_probability_per_time_squared":charge**2*reduced**2/(2*omega),
                          "signed_standing_wave_rings_only_work_difference":odd_work})
        sectors.append({"bias":bias,"elastic_internal_spectrum":e,"signed_edge_current":current,
                        "axial_modes":modes,"inclusive_initial_one_photon_coefficient_same_internal_state":
                        charge**2*current**2*area_var,"short_pulse_first_integral_norm":amp,
                        "short_pulse_one_photon_probability_interval":[max(0,amp-remainder)**2,(amp+remainder)**2]})
    assert sectors[1]["short_pulse_one_photon_probability_interval"][1] < sectors[2]["short_pulse_one_photon_probability_interval"][0]
    real_rows=[]
    for w in cfg["winding_orders"]:
        k=2*np.pi*w/shape[0]
        # A real y,x,-y route alongside vacuum-elastically identical straight x.
        f=np.array([np.exp(-1j*k/2),1-np.exp(-1j*k),0])
        y=(np.expm1(1j*k)*f)[1]
        assert abs(y+4*np.sin(k/2)**2)<1e-14
        real_rows.append({"winding_x":w,"reduced_transverse_over_sqrt_Uy_a":abs(y)})
    return {"charge":charge,"shape":shape,"ring_bare_hop":TAU,"pulse_time":T,
            "standing_wave_amplitude":STANDING_AMPLITUDE,"link_variance":cov,"plaquette_variance":area_var,
            "corner_transport_bare":bare,"half_center_hessian_diagonal":elastic,
            "sectors":sectors,"one_photon_state_error_bound":remainder,"real_detour_check":real_rows}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),14)+0.
    return x


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return abs(a-b)<1e-13


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate())
    path=HERE/"independent_results.json"
    if args.check:
        assert close(result,json.loads(path.read_text(encoding="utf8")))
        print("3602 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
