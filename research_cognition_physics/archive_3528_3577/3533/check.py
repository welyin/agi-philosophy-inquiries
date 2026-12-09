"""Four Maxwell sites with dynamical link phases: force, full closed circuits, causal precursor."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def setup(p):
    z = np.array(p["kinetic"])
    incidence = np.diff(np.eye(len(z)),axis=0)
    laplacian = incidence.T@np.diag(p["edge_stiffness"])@incidence
    inverse_sqrt = np.diag(1/np.sqrt(z))
    canonical = inverse_sqrt@laplacian@inverse_sqrt
    eigen, vec = np.linalg.eigh(canonical)
    assert abs(eigen[0]) < 1e-13 and eigen[1]>0
    eigen[0] = 0.
    matter = {}
    context = {}
    for name,data in p["materials"].items():
        s = data["first_probability"]
        excited = np.array([math.sqrt(1-s),-math.sqrt(s)])
        h = data["ground_energy"]*np.eye(2)+data["excitation_gap"]*np.outer(excited,excited)
        energies,states = np.linalg.eigh(h)
        prob = np.zeros(len(z))
        prob[data["sites"]] = states[:,0]**2
        matter[name] = prob
        context[name] = dict(onsite_pair_matrix=h.tolist(),energies=energies.tolist(),probability=prob.tolist())
    matter.update(end0=np.eye(4)[0],end3=np.eye(4)[3],balanced=z/z.sum())
    mode_ports = {name:vec.T@inverse_sqrt@v for name,v in matter.items()}
    for v in mode_ports.values():
        assert np.isclose(v[0]**2,1/z.sum())
    return z,canonical,np.sqrt(eigen),mode_ports,context


def static(mass,weights,r):
    mr = mass*r
    force = np.dot(weights,(1+mr)*np.exp(-mr))
    potential = np.dot(weights,np.exp(-mr))
    return float(potential),float(force)


def circuit(k,r,a,count):
    # Entire line integrals over two closed loops, with equal periodic quadrature.
    theta = 2*np.pi*np.arange(count)/count
    c,s = np.cos(theta),np.sin(theta)
    x = r+a*(c[:,None]-c)
    y = a*(s[:,None]-s)
    distance = np.sqrt(x*x+y*y)
    tangent_dot = c[:,None]*c+s[:,None]*s
    # Return 4 pi r^3 times mutual transfer / (pi a^2)^2.
    return 4*r**3/a**2*np.mean(tangent_dot*np.exp(1j*k*distance)/distance)


def dynamic(mass,ports,r,omega,a):
    k = np.sqrt((omega+0j)**2-mass**2)
    circuits = np.array([circuit(kn,r,a,96) for kn in k])
    coarse = np.array([circuit(kn,r,a,56) for kn in k])
    assert np.max(abs(coarse-circuits))<3e-8
    answers={}
    for left,right in [("A","A"),("A","B"),("B","B"),("balanced","B")]:
        w = ports[left]*ports[right]
        transfer = w@circuits
        zero = w[0]*circuits[0]
        ratio = transfer/zero
        row = dict(normalized_mutual_re=transfer.real,normalized_mutual_im=transfer.imag,
                   zero_mode_ratio_re=ratio.real,zero_mode_ratio_im=ratio.imag,
                   relative_departure=abs(ratio-1))
        if omega < mass[1]:
            min_r = r-2*a
            x = min_r*math.sqrt(mass[1]**2-omega**2)
            xmax = max(1.,x)
            heavy_bound = (np.linalg.norm(ports[left][1:])*np.linalg.norm(ports[right][1:])*
                           (r/min_r)**3*(1+xmax+xmax*xmax)*math.exp(-xmax))
            row["relative_bound"] = heavy_bound/abs(zero)
            assert abs(transfer-zero) <= heavy_bound+2e-10
        answers[left+"_"+right] = row
    return answers


def cone_packet(z,canonical,r,duration,times):
    # Tail: 4 pi G = sum_n c_n (t^2-r^2)^n. Direct matrix powers, no spectral subtraction.
    power = canonical.copy()
    coeffs = []
    for n in range(18):
        mn = power[0,3]/math.sqrt(z[0]*z[3])
        denom = 2**(2*n+1)*math.factorial(n)*math.factorial(n+1)
        coeffs.append((-1)**(n+1)*mn/denom)
        power = power@canonical
    assert coeffs[0]==coeffs[1]==0 and coeffs[2]>0
    poly = np.polynomial.polynomial
    d1,d2 = poly.polyder(coeffs),poly.polyder(coeffs,2)
    def received(elapsed,nodes):
        lo,hi=max(0,elapsed-duration),elapsed
        u,w=np.polynomial.legendre.leggauss(nodes)
        u=(hi-lo)*u/2+(hi+lo)/2
        s = u*(2*r+u)
        impulse = 4*poly.polyval(s,d1)-4*r*r*poly.polyval(s,d2)
        drive = np.sin(np.pi*(elapsed-u)/duration)**2
        return (hi-lo)/2*np.dot(w,impulse*drive)
    vals = [received(t,48) for t in times]
    np.testing.assert_allclose(vals,[received(t,24) for t in times],rtol=2e-13,atol=1e-15)
    return dict(first_tail_coefficient=coeffs[2],magnetic_impulse_step=-8*r*r*coeffs[2],
                point_loop_pulse_4pi_B=vals)


def calc(p):
    z,canonical,mass,ports,materials = setup(p)
    g0 = 1/z.sum()
    stat=[]
    for r in p["static_separations"]:
        for left,right in [("A","A"),("A","B"),("B","B"),("end0","end3"),("balanced","B")]:
            w = ports[left]*ports[right]
            v,f = static(mass,w,r)
            bound = (np.linalg.norm(ports[left][1:])*np.linalg.norm(ports[right][1:])*
                     (1+mass[1]*r)*np.exp(-mass[1]*r)/g0)
            assert abs(f/g0-1)<=bound+1e-13
            h=1e-4
            vp=static(mass,w,r+h)[0]/(r+h)
            vm=static(mass,w,r-h)[0]/(r-h)
            assert abs(-r*r*(vp-vm)/(2*h)-f)<1e-8
            stat.append(dict(r=r,pair=left+"_"+right,potential_4pi_r=v,force_4pi_r2=f,
                             zero_mode_force_ratio=f/g0,relative_force_bound=bound))
    dyn=[dict(r=r,omega=omega,pairs=dynamic(mass,ports,r,omega,p["ring_radius"]))
         for r in p["ring_separations"] for omega in p["drive_frequencies"]]
    q=.73
    raw=np.diag(1/np.sqrt(z))
    for nm,v in ports.items():
        # Diagonal source with precisely the kinetic weights is dark to all heavy modes.
        if nm=="balanced":
            assert np.max(abs(v[1:]))<1e-14
    direct=raw@np.linalg.inv(canonical+q*q*np.eye(len(z)))@raw
    np.testing.assert_allclose(direct[0,3],np.sum(ports["end0"]*ports["end3"]/(q*q+mass*mass)))
    return dict(tree_masses=mass.tolist(),zero_mode_residue=g0,materials=materials,forces=stat,
                closed_circuit_frequency_response=dyn,
                distinct_end_front=cone_packet(z,canonical,p["front_distance"],p["pulse_duration"],
                                                p["elapsed_since_front"]))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,(float,int)):
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=3e-9),(a,b)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calc(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3533: charge sum, Yukawa force, finite closed loops and causal graph-distance tail verified")
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
