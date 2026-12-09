"""Same two-resonator scattering map: pulse delay, support impulse and partner overlap."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"inputs.json").read_bytes())
width=np.array(C["linewidths"])
slope=np.array(C["shape_slopes"])
offset=np.array(C["offsets"])
eye=np.eye(2,dtype=complex)
angle=C["bright_angle_over_pi"]*np.pi
bright=np.array([[1.,0.],[np.cos(angle),np.sin(angle)]])
proj=np.array([np.outer(b,b) for b in bright])


def scatter(z,u):
    delta=z-offset-slope*u
    phase=(delta-0.5j*width)/(delta+0.5j*width)
    layers=eye+(phase[:,None,None]-1)*proj
    return layers[1]@layers[0],layers[0]


def generators():
    total,s1=scatter(0.,0.)
    weight=width/(offset**2+width**2/4)
    parts=np.array([weight[0]*proj[0],weight[1]*s1.conj().T@proj[1]@s1])
    pair=[parts.sum(axis=0),-np.tensordot(slope,parts,axes=1)]
    for i,q in enumerate(pair):
        h=1e-6
        args=np.zeros(2)
        args[i]=h
        num=-1j*total.conj().T@(scatter(*args)[0]-scatter(*(-args))[0])/(2*h)
        np.testing.assert_allclose(q,num,atol=1e-9)
    return pair,parts


def bandwidth_test():
    """Fourier-resolve the actual outgoing packet in arrival time and support momentum."""
    nz, nu = 192, 192
    sigma_z, sigma_u = .06, .04
    z = np.linspace(-8*sigma_z,8*sigma_z,nz,endpoint=False)[:,None]
    u = np.linspace(-8*sigma_u,8*sigma_u,nu,endpoint=False)[None,:]
    envelope = np.exp(-.25*((z/sigma_z)**2+(u/sigma_u)**2))
    envelope /= np.linalg.norm(envelope)
    layers, dwells = [], []
    for d,s,g,p in zip(offset,slope,width,proj):
        detuning = z-d-s*u
        phase = (detuning-.5j*g)/(detuning+.5j*g)
        layers.append(eye+(phase-1)[:,:,None,None]*p)
        dwells.append(g/(detuning**2+g**2/4))
    scattering = layers[1]@layers[0]
    centered = scatter(0,0)[0].conj().T@scattering
    overlap = np.trace(centered,axis1=-2,axis2=-1)/2
    bell_fidelity = np.sum(envelope**2*abs(overlap)**2)
    arrival = 2*np.pi*np.fft.fftfreq(nz,16*sigma_z/nz)
    momentum = 2*np.pi*np.fft.fftfreq(nu,16*sigma_u/nu)
    output = {}
    for key,ket in {"rail1":eye[0],"rail2":eye[1],"quadrature":np.array([1,1j])/np.sqrt(2)}.items():
        amp = (scattering@ket)*envelope[:,:,None]
        joint = np.abs(np.fft.fft2(amp,axes=(0,1),norm="ortho"))**2
        port = joint.sum(axis=(0,1))
        assert abs(sum(port)-1)<1e-12
        time_shift = np.dot(arrival,joint.sum(axis=(1,2)))
        kick = np.dot(momentum,joint.sum(axis=(0,2)))
        first = dwells[0]*abs(bright[0]@ket)**2
        second = dwells[1]*abs((layers[0]@ket)@bright[1])**2
        by_site = np.array([np.sum(envelope**2*val) for val in (first,second)])
        np.testing.assert_allclose([sum(by_site),-slope@by_site],[time_shift,kick],atol=2e-10)
        output[key] = {"time_centroid":time_shift,"support_momentum_centroid":kick,
                       "second_port_probability":port[1],"integrated_site_dwell":by_site.tolist()}
    cross = (output["rail1"]["support_momentum_centroid"]-output["rail2"]["support_momentum_centroid"])/2
    return {"rms_frequency":sigma_z,"rms_shape":sigma_u,"encoded_Bell_fidelity":bell_fidelity,
            "partner_Z_times_support_momentum":cross,"wavepackets":output}


def run():
    s0=scatter(0.,0.)[0]
    (delay,kick),parts=generators()
    centered=[q-eye*q.trace()/2 for q in (delay,kick)]
    metric=np.array([[(v@w).trace().real/2 for w in centered] for v in centered])
    det=np.linalg.det(metric)
    comm=delay@kick-kick@delay
    assert det>0 and np.isclose(det,-(comm@comm).trace().real/8)
    best=-metric[0,1]/metric[0,0]
    residual=det/metric[0,0]
    states={"rail1":[1,0],"rail2":[0,1],"plus":[1,1],"quadrature":[1,1j]}
    records={}
    for name,ket in states.items():
        v=np.array(ket)/np.linalg.norm(ket)
        dwell=np.array([np.vdot(v,a@v).real for a in parts])
        records[name]={"dwell_by_site":dwell.tolist(),"time_shift":sum(dwell),
                       "impulse":-slope@dwell,"second_port_probability":float(abs((s0@v)[1])**2)}
    # Each narrow spectral bin addresses the same two-rail incoming qubit and its untouched reference.
    nodes,weights=np.polynomial.hermite.hermgauss(C["gauss_order"])
    rows={}
    for sigma in C["shape_rms"]:
        row={}
        for name,comp in {"fixed_frequency":0,"best_local_retuning":best,"follow_first_only":slope[0]}.items():
            f=0.
            for t,p in zip(nodes,weights/np.sqrt(np.pi)):
                u=np.sqrt(2)*sigma*t
                sm=scatter(comp*u,u)[0]
                f+=p*abs(np.trace(s0.conj().T@sm)/2)**2
            direction=np.array([comp,1])
            leading=float(direction@metric@direction)
            row[name]={"joint_entanglement_infidelity":float(1-f),
                       "quadratic_prediction":sigma**2*leading}
        rows[str(sigma)]=row
    assert abs(rows["0.01"]["best_local_retuning"]["joint_entanglement_infidelity"]/(residual*1e-4)-1)<.002
    return {"delay_and_impulse_readouts":records,"traceless_second_order_metric":metric.tolist(),
            "determinant":det,"best_detuning_per_shape":best,
            "remaining_partner_loss_per_shape_variance":residual,"gaussian_ensemble":rows,
            "direct_Fourier_packet":bandwidth_test()}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    data=run()
    if p.parse_args().check:
        verify(data,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("3244: two local occupation integrals, pulse and impulse generators, reference loss and direct spectra verified")
