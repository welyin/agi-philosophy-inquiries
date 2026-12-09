"""Finite SU(2) matrices in the specified bosonic SU(10) gauge-scalar action."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def spins(n):
    j = (n-1)/2
    m = np.arange(j, -j-1, -1.)
    up = np.diag(np.sqrt((j-m[1:])*(j+m[1:]+1)), 1)
    return [0.5*(up+up.T), (up-up.T)/(2j), np.diag(m)]


def operator(left, right, a, b):
    n, m = left[0].shape[0], right[0].shape[0]
    # Row-major vectorization, so the right-adjoint action uses a transpose.
    d = [a*np.kron(j,np.eye(m))-b*np.kron(np.eye(n),k.T) for j,k in zip(left,right)]
    return sum(x.conj().T@x for x in d)


def full_potential(blocks, scales, mu, lam):
    xs = []
    for direction in range(3):
        left, right = (scale*block[direction] for scale,block in zip(scales,blocks))
        cross = np.zeros((len(left),len(right)))
        xs.append(np.block([[left,cross],[cross.T,right]]))
    total = 0.
    for i in range(3):
        j,k = (i+1)%3,(i+2)%3
        residual = 1j*(xs[j]@xs[k]-xs[k]@xs[j])+mu*xs[i]
        total += np.vdot(residual,residual).real
    return lam*total/2


def triangle_phase(blocks, angle):
    normals = [[0,0,1],[1,0,0],[math.cos(angle),math.sin(angle),0]]
    states = []
    for normal in normals:
        rays = []
        for block in blocks:
            _,vec = np.linalg.eigh(sum(t*j for t,j in zip(normal,block)))
            rays.append(vec[:,-1])
        states.append(np.kron(rays[0],rays[1].conj()))
    return float(np.angle(np.prod([np.vdot(states[i],states[(i+1)%3]) for i in range(3)])))


def realization(inp,n,m):
    g,mu,lam = (inp[x] for x in ("g","mu","lambda"))
    length = inp["box_length"]
    momentum = 2*np.pi*inp["opposite_momentum_integer"]/length
    ns = np.array([n,m])
    casimir = (ns**2-1)/4
    blocks = [spins(n),spins(m)]
    min_l,max_l = (n-m)//2,(n+m-2)//2
    omega = mu*math.sqrt(lam)
    inertias = length**3*ns*casimir
    central = operator(*blocks,mu,mu)
    roots = np.linalg.eigvalsh(central)*g**2
    levels = np.arange(min_l,max_l+1)
    expected = np.repeat((g*mu)**2*levels*(levels+1),2*levels+1)
    np.testing.assert_allclose(roots,expected,rtol=2e-13,atol=2e-13)
    # The singlet and the KK l=1 used to calibrate R are in a diagonal block.
    diag = np.linalg.eigvalsh(operator(blocks[1],blocks[1],mu,mu))*g**2
    np.testing.assert_allclose(diag[:4],[0]+[2*(g*mu)**2]*3,atol=1e-13)
    assert full_potential(blocks,[mu,mu],mu,lam)<1e-24
    h = mu*1e-4
    for i in range(2):
        curve = []
        for s in (-1,0,1):
            scales = np.array([mu,mu])
            scales[i] += s*h
            curve.append(full_potential(blocks,scales,mu,lam))
        np.testing.assert_allclose((curve[0]+curve[2]-2*curve[1])/h**2/(ns[i]*casimir[i]),omega**2,rtol=2e-8)
    scales = mu*(1+np.array([1,-1])*inp["relative_radius_displacement"])
    shifted = np.linalg.eigvalsh(operator(*blocks,*scales))*g**2
    all_lines = []
    index = 0
    for l in levels:
        angular = l*(l+1)
        mass2 = (g*mu)**2*angular
        energy = 2*math.sqrt(momentum**2+mass2)
        dmass2 = g**2*mu*(angular+np.array([casimir[0]-casimir[1],casimir[1]-casimir[0]]))
        force = -dmass2/(energy/2)
        for i in range(2):
            pairs = []
            for s in (-1,1):
                a,b = mu+s*h*(i==0),mu+s*h*(i==1)
                value = np.linalg.eigvalsh(operator(*blocks,a,b))[index]*g**2
                pairs.append(2*math.sqrt(momentum**2+value))
            np.testing.assert_allclose(-(pairs[1]-pairs[0])/(2*h),force[i],rtol=1e-7,atol=1e-9)
        a,b = scales
        predicted = g*g*(a*b*angular+(a-b)*(a*casimir[0]-b*casimir[1]))
        np.testing.assert_allclose(shifted[index:index+2*l+1],predicted,rtol=2e-13)
        shift = 2*force/(inertias*omega**2)
        width = 1/np.sqrt(2*inertias*omega)
        all_lines.append(dict(l=int(l),complex_multiplicity=int(2*l+1),M2=mass2,
                              shifted_M2=predicted,pair_energy=energy,force_on_scales=force.tolist(),
                              initial_acceleration=(force/inertias).tolist(),
                              mean_half_cycle_shift=shift.tolist(),
                              shift_in_vacuum_widths=(shift/width).tolist()))
        index += 2*l+1
    phase = triangle_phase(blocks,inp["triangle_azimuth_rad"])
    assert abs(phase-(n-m)*inp["triangle_azimuth_rad"]/2)<1e-12
    relative_charge = g*math.sqrt(1/n+1/m)
    return dict(partition=[n,m],fibre_chern_orientation_number=n-m,triangle_phase=phase,
                relative_U1_charge_normalized_trace=relative_charge,radial_inertia=inertias.tolist(),
                radial_vacuum_width=(1/np.sqrt(2*inertias*omega)).tolist(),rectangular_lines=all_lines)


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
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-14),(a,b)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    p = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    omega = p["mu"]*math.sqrt(p["lambda"])
    radius = 1/(p["mu"]*p["g"])
    result = dict(KK_radius=radius,breathing_mass=omega,breathing_mass_times_radius=omega*radius,
                  half_breathing_period=math.pi/omega,models=[realization(p,*s) for s in p["rank_partitions"]])
    target = HERE/"results.json"
    if args.parse_args().check:
        compare(result,json.loads(target.read_text(encoding="utf-8")))
        print("3538: two matrix vacua, angular towers, orientation phases and neutral-pair backreaction verified")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
