"""A transported charge writes the very conjugate electric field being measured."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def itinerary(commands):
    position = np.zeros(3, dtype=int)
    edges = []
    for command in commands:
        axis, orient = abs(command)-1, int(np.sign(command))
        after = position.copy()
        after[axis] += orient
        base = position.copy() if orient>0 else after.copy()
        edges.append((tuple(base),axis,orient))
        position = after
    assert not np.any(position)
    return edges


def check_gauss(legs, shape):
    flux=np.zeros(tuple(shape)+(3,), dtype=int)
    rho=np.zeros(shape, dtype=int)
    mobile=np.zeros(3, dtype=int)
    for base,axis,sign in legs:
        flux[tuple(np.array(base)%shape)+(axis,)] += sign
        rho[tuple(mobile%shape)] -= 1
        mobile[axis] += sign
        rho[tuple(mobile%shape)] += 1
        divergence=sum(np.roll(flux[...,i],1,axis=i)-flux[...,i] for i in range(3))
        assert np.array_equal(rho, divergence)


def loop_transform(legs, k, volume):
    current = np.zeros_like(k, dtype=complex)
    for r,axis,sign in legs:
        pos = np.array(r,dtype=float)
        pos[axis] += .5
        current[...,axis] += sign*np.exp(-1j*(k@pos))/np.sqrt(volume)
    return current


def analyze_mode(alpha,b,idx):
    n=b[idx]/np.linalg.norm(b[idx])
    u=np.array([1.,0.,0.])-n*n[0]
    u/=np.linalg.norm(u)
    v=np.cross(n,u)
    x,z = np.dot(u,alpha[idx]),np.dot(v,alpha[idx])
    circ=np.array([abs(x-1j*z)**2,abs(x+1j*z)**2])/2
    total=circ.sum()
    return {"mean_quanta":total,"signed_circular_fraction":(circ[0]-circ[1])/total,
            "probability_click_in_plus_minus":-np.expm1(-circ)}


def calculate(cfg):
    substrate=json.loads((HERE/cfg["lengths_from"]).read_text(encoding="utf8"))
    lengths=substrate["equilibrium_bond"]*np.array(substrate["axis_stretches"])
    gamma=lengths*np.exp((1-lengths**2)/2)
    charge=cfg["unit_charge"]
    impedance=2*cfg["single_x_hop_work"]*gamma[0]**2/charge**2
    electric=impedance/gamma**2
    magnetic=gamma[[1,2,0]]**2*gamma[[2,0,1]]**2/impedance
    shape=tuple(cfg["cells"])
    volume=np.prod(shape)
    k=np.stack(np.meshgrid(*[2*np.pi*np.fft.fftfreq(n) for n in shape],indexing="ij"),axis=-1)
    b=2*gamma*np.sin(k/2)
    omega=np.linalg.norm(b,axis=-1)
    delay=np.pi/(2*omega[tuple(cfg["quarter_period_winding"])])
    xy=itinerary(cfg["xy_loop_signed_axes"])
    yz=itinerary(cfg["yz_loop_signed_axes"])
    check_gauss(xy+yz,shape)
    check_gauss(yz+xy,shape)
    for winding in cfg["readout_windings"]:
        ix=tuple(np.array(winding)%shape)
        v=2*np.sin(k[ix]/2)
        curl=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        stiffness=(np.sqrt(magnetic)[:,None]*curl)*np.sqrt(electric)[None,:]
        np.testing.assert_allclose(np.linalg.eigvalsh(stiffness.T@stiffness),
                                   [0,omega[ix]**2,omega[ix]**2],atol=4e-14)
    one=loop_transform(xy,k,volume)
    two=loop_transform(yz,k,volume)
    def displacement(current):
        momentum=charge*np.sqrt(electric)*current
        assert np.max(abs(np.sum(b*momentum,axis=-1)))<1e-13
        assert np.linalg.norm(momentum[0,0,0])<1e-14
        return np.divide(1j*momentum,np.sqrt(2*omega)[...,None],
                         out=np.zeros_like(momentum),where=omega[...,None]>0)
    def mean_e(current,t,loc,axis):
        p=np.array(loc,dtype=float)
        p[axis]+=.5
        return charge*np.real(np.sum(current[...,axis]*np.cos(omega*t)*np.exp(1j*(k@p))))/np.sqrt(volume)
    d1,d2=displacement(one),displacement(two)
    phase=np.exp(-1j*omega*delay)[...,None]
    alphas=[phase*d1+d2,phase*d2+d1]
    rows=[]
    for alpha,first,second,prior,last in zip(alphas,[xy,yz],[yz,xy],[one,two],[two,one]):
        works=[]
        for group,influence in [(first,None),(second,prior)]:
            extra={}
            for base,axis,sign in group:
                field=0. if influence is None else mean_e(influence,delay,base,axis)
                key=(base,axis)
                field+=extra.get(key,0.)
                works.append(electric[axis]*(charge**2/2+sign*charge*field))
                extra[key]=extra.get(key,0.)+sign*charge
        number=np.sum(abs(alpha)**2,axis=-1)
        radiated=np.sum(omega*number)
        assert abs(sum(works)-radiated)<2e-13
        mode=[analyze_mode(alpha,b,tuple(np.array(w)%shape)) for w in cfg["readout_windings"]]
        remote=[]
        axis=cfg["remote_probe_axis"]
        for t in cfg["remote_free_times_after_writing"]:
            loc=cfg["remote_probe_origin"]
            f=mean_e(prior,delay+t,loc,axis)+mean_e(last,t,loc,axis)
            # A second charge with an opposite static compensator, same directed edge.
            remote.append(2*charge*electric[axis]*f)
        rows.append({"per_leg_source_work":works,"total_source_work":radiated,
                     "total_mean_quanta":number.sum(),"mode_readouts":mode,
                     "remote_opposite_test_hop_work_difference":remote})
    diff=np.sum(abs(alphas[0]-alphas[1])**2)
    visibility=np.exp(-diff/2)
    assert abs(rows[0]["total_source_work"]-rows[1]["total_source_work"])<1e-12
    assert np.allclose([rows[0]["mode_readouts"][2]["mean_quanta"],
                        rows[0]["mode_readouts"][3]["mean_quanta"]],
                       [rows[1]["mode_readouts"][3]["mean_quanta"],
                        rows[1]["mode_readouts"][2]["mean_quanta"]],atol=1e-14)
    harmonic_bound=1.5*cfg["canonical_harmonic_momentum_support_per_axis"]**2
    energy_bound=(8*abs(charge)*np.sqrt(max(electric)/2)+np.sqrt(harmonic_bound))**2
    generator_bound=np.sqrt(energy_bound**2+omega.max()*energy_bound)
    gate_time=sum(np.pi/(2*gamma[axis]) for _,axis,_ in xy+yz)
    padded_time=8*np.pi/(2*min(gamma))
    fast_time=padded_time/cfg["continuous_field_fast_hop_multiplier"]
    mult=cfg["same_spectrum_impedance_factor"]
    return {"gamma":gamma,"electric_coefficients":electric,"magnetic_coefficients_yz_zx_xy":magnetic,
            "impedance":impedance,"delay":delay,"max_frequency":omega.max(),
            "orders_xy_then_yz_and_reverse":rows,"path_visibility":visibility,
            "same_spectrum_scaled_impedance_single_hop_work":mult*cfg["single_x_hop_work"],
            "same_spectrum_scaled_impedance_visibility":visibility**mult,
            "stopped_field_sum_active_gate_durations":gate_time/cfg["stopped_field_hop_multiplier"],
            "stopped_field_eight_padded_slots":padded_time/cfg["stopped_field_hop_multiplier"],
            "always_on_eight_gate_time":fast_time,"always_on_state_norm_error_bound":fast_time*generator_bound,
            "intermediate_field_energy_bound":energy_bound}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [rounded(v) for v in x]
    return round(float(x),12)+0.


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=rounded(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==data
        print("3594 OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
