"""Reconstruct the spatial photon source test using physical boundary work on pinned strings."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
P = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("screens", BASE.parent / "2659/check.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)
cut = screen.cut
RAYS = np.column_stack((cut.NULL,np.zeros(8)))


def difference(wave, coord, box):
    box = np.asarray(box)
    widths = box[:,1]-box[:,0]
    phases = wave[:3]*widths
    others = np.delete(phases,coord)
    return (2j*np.sin(phases[coord]/2)*np.exp(1j*wave[:3]@box.mean(axis=1)) *
            np.prod(np.sinc(others/(2*np.pi))))


def pressure_fourier(m,n):
    # Measure the normal stress from the boundary electric/magnetic amplitudes on three faces.
    N = 24
    x,y = np.meshgrid(np.arange(N)/N,np.arange(N)/N,indexing="ij")
    X,Y = m*np.pi*x,n*np.pi*y
    b,a = n/np.hypot(m,n),m/np.hypot(m,n)
    ez = np.sin(X)*np.sin(Y)
    bx,by = b*np.sin(X)*np.cos(Y),-a*np.cos(X)*np.sin(Y)
    cap = (bx**2+by**2-ez**2)/2
    side = (b*np.sin(X))**2/2
    load = P["side_lever"]*side + P["cap_lever"]*cap
    fft = np.fft.fft2(load)/N**2
    freqs = 2*np.pi*np.fft.fftfreq(N,1/N)
    for i,j in zip(*np.where(abs(fft)>1.e-12)):
        if i:  # The x-constant load has a pinned quadratic particular solution with zero closed flux.
            yield np.array([0.,freqs[i],freqs[j],0.]),fft[i,j]


def box_predictions(m,n,box,decoder):
    dt,dx,dy = np.diff(np.asarray(box),axis=1).ravel()
    light = 0j
    matter = 0j
    for wave,force in pressure_fourier(m,n):
        # The endpoint compensation in q is x independent and has zero closed flux.
        q = force/wave[1]**2
        h = 2*q*np.diag([0.,0.,1.,-1.])
        riem, ric, weyl = screen.curvature_from_metric(wave,h)
        read = decoder @ screen.spot_readings(riem)
        assert np.max(abs(read-screen.current(weyl))) < 1.e-12
        assert abs(ric[0,0]+ric[1,1]) < 1.e-12
        observed = 2*dx*sum(read[i]*difference(wave,i,box)/w for i,w in enumerate((dt,dx,dy)))
        window = cut.multiplier(wave[:3])*screen.shear_multiplier(wave)
        light += window*observed
    for wave,T in screen.stress_fourier(m,n):
        Ay,tx,xy = cut.parts(np.einsum("ia,ab,ib->i",RAYS,T,RAYS))
        expected = Ay*difference(wave,1,box) - dx/dt*tx*difference(wave,0,box) - dx/dy*xy*difference(wave,2,box)
        matter += cut.multiplier(wave[:3])*screen.shear_multiplier(wave)*expected
    assert abs(light.imag)+abs(matter.imag)<1.e-12
    assert abs(light-matter)<1.e-11
    return round(float(light.real),10)


def mesh_check(m,n,N):
    # Real finite pinned chain. Read displacements over twice the mechanical link baseline.
    j = np.arange(1,N)
    x = j/N
    y = .317
    b = n**2/(m*m+n*n)
    Y = np.cos(2*n*np.pi*y)
    F0 = (2*b-b*Y)/4
    F1 = (-1-b+Y)/4
    k = 2*np.pi*m
    force = F0 + F1*np.cos(k*x)
    matrix = (2*np.eye(N-1)-np.eye(N-1,k=1)-np.eye(N-1,k=-1))*N**2
    q = np.pad(np.linalg.solve(matrix,force),(1,1))
    sampled = -(q[:-4]-2*q[2:-2]+q[4:])*(N/2)**2
    predicted = F0+F1*np.cos(k*np.arange(2,N-1)/N)*np.cos(k/(2*N))**2
    assert max(abs(predicted-sampled))<2.e-11
    work = (force @ q[1:-1])/N
    energy = N * (np.diff(q)@np.diff(q))/2
    assert abs(work-2*energy)<1.e-12
    return round(float(abs(F1)*np.sin(k/(2*N))**2),10)


def virtual_work():
    # Side COM collecting plate and independent endcap share the coordinates; N equal area tines.
    rng = np.random.default_rng(2662)
    d = screen.PARAMS["depth_over_L"]
    dy = 1/17
    dq = rng.normal(size=(13,17))
    side = rng.normal(size=(13,1))
    cap = rng.normal(size=dq.shape)
    side_displacement = (2/d)*dq.sum(axis=1,keepdims=True)*dy
    port_work = (d*side*side_displacement).sum()/13 - (cap*dq).sum()*dy/13
    strip_work = ((2*side-cap)*dq).sum()*dy/13
    assert abs(port_work-strip_work) < 1.e-12
    return round(float(port_work),10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    decode = screen.calibration()[0]
    boxes = {f"TM{m}{n}0":[box_predictions(m,n,box,decode) for box in P["boxes"]]
             for m,n in P["modes"]}
    # All quadrature weights are positive, and the full kernel remains inside this y radius.
    support = (cut.SETTINGS["null_segment_over_L"]*abs(cut.AXES[:,1]).sum()+
               2*screen.PARAMS["shear_length_over_L"])
    source_lower = .8*np.cos(np.pi*support)**2
    assert source_lower>.71
    result = {"round":2662,"signed_screen_and_matter_values":boxes,
              "virtual_work_example":virtual_work(),
              "mesh_pointwise_bound_TM210":[mesh_check(2,1,N) for N in P["coarse_nodes"]],
              "x_ray_Rkk":0.,"x_ray_TM210_source_lower_bound":round(float(source_lower),10),
              "y_kernel_half_support":round(float(support),10)}
    blob = json.dumps(result,sort_keys=True,indent=2)+"\n"
    file = BASE/"results.json"
    if args.check:
        if json.loads(file.read_text(encoding="utf-8")) != result:
            raise SystemExit("2662 replay differs")
    else:
        file.write_text(blob,encoding="utf-8")
    print("2662 main",hashlib.sha256(blob.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
