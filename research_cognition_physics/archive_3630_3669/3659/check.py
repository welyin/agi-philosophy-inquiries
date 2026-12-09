import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

from itertools import product


def offset_h(i,j):
    return np.bitwise_xor(np.eye(3,dtype=int)[i],np.eye(3,dtype=int)[j])


def derivative(field, offset, axis):
    # Value at the other half-grid in this direction, using nearest samples.
    if offset[axis] == 0:
        return np.roll(field,-1,axis)-field
    return field-np.roll(field,1,axis)


def symbols(q,h):
    q2=q@q
    return (q2*(h-np.eye(3)*np.trace(h))+np.outer(q,q)*np.trace(h)
            +np.eye(3)*(q@h@q)-np.outer(q,h@q)-np.outer(h@q,q))


def real_test(q, momenta, L):
    coord=np.moveaxis(np.indices((L,L,L)),0,-1)
    eta=np.array([[.7,.37,-.53],[.37,-.64,.55],[-.53,.55,.43]])
    def mode(offset):
        return np.exp(1j*((coord+np.asarray(offset)/2)@momenta))
    tensor=[[eta[i,j]*mode(offset_h(i,j)) for j in range(3)] for i in range(3)]
    trace=sum(tensor[i][i] for i in range(3))
    div=[sum(derivative(tensor[i][j],offset_h(i,j),j) for j in range(3)) for i in range(3)]
    zero=np.zeros(3,dtype=int)
    eye=np.eye(3,dtype=int)
    def lap(field,offset):
        return sum(derivative(derivative(field,offset,a),offset^eye[a],a) for a in range(3))
    divdiv=sum(derivative(div[i],eye[i],i) for i in range(3))
    pred=symbols(q,eta)
    errors=[]
    for i,j in product(range(3),repeat=2):
        # Symbol K with q_i q_j = -D_i D_j.
        comp=(-lap(tensor[i][j],offset_h(i,j))
              -derivative(derivative(trace,zero,j),eye[j],i)
              +derivative(div[j],eye[j],i)+derivative(div[i],eye[i],j))
        if i==j:
            comp+=lap(trace,zero)-divdiv
        errors.append(np.max(abs(comp-pred[i,j]*mode(offset_h(i,j)))))
    return max(errors)


def retarded_kernel(q, x, y, tt, cross, ratios):
    # Compare all 36 polarized response entries, not a fitted source combination.
    n=q/np.linalg.norm(q)
    P=np.eye(3)-np.outer(n,n)
    metric=np.diag([-1.,1.,1.,1.])
    rows=[]
    for ratio in ratios:
        parts=[]
        four=[]
        for rho,jx,jy,s,hp,hc in np.eye(6):
            current=jx*x+jy*y+ratio*rho*n
            shear=hp*tt+hc*cross
            plane_current=jx*x+jy*y
            spatial=(shear+s*P/2+ratio*(np.outer(n,plane_current)+np.outer(plane_current,n))
                     +ratio**2*rho*np.outer(n,n))
            T=np.zeros((4,4))
            T[0,0]=rho
            T[0,1:]=T[1:,0]=current
            T[1:,1:]=spatial
            np.testing.assert_allclose(np.r_[-ratio,n]@T,0,atol=1e-13)
            parts.append((rho,plane_current,s,shear))
            four.append(T)
        canonical=np.zeros((6,6))
        covariant=np.zeros_like(canonical)
        for i,(r,j,s,A) in enumerate(parts):
            for k,(v,l,t,B) in enumerate(parts):
                instantaneous=(1-ratio**2)*r*v+r*t+v*s-4*j@l
                propagating=2*np.sum(A*B)/(1-ratio**2)
                canonical[i,k]=instantaneous+propagating
                a,b=four[i],four[k]
                covariant[i,k]=(2*np.trace(metric@a@metric@b)
                                -np.trace(metric@a)*np.trace(metric@b))/(1-ratio**2)
        error=np.max(abs(covariant-canonical))
        assert error<2e-13
        rows.append(dict(omega_over_q=ratio,full_kernel_error=error,
                         unit_shear=canonical[4,4],unit_density_with_longitudinal_flow=canonical[0,0]))
    return rows


def compute(cfg):
    u,v,g=cfg["u"],cfg["v"],cfg["coupling"]
    L=cfg["sites"]
    k=2*np.pi*np.array(cfg["mode"])/L
    q=2*np.sin(k/2)
    q2=q@q
    n=q/np.sqrt(q2)
    P=np.eye(3)-np.outer(n,n)
    x=np.cross(n,[0,0,1]); x/=np.linalg.norm(x)
    y=np.cross(n,x)
    tt=(np.outer(x,x)-np.outer(y,y))/np.sqrt(2)
    cross=(np.outer(x,y)+np.outer(y,x))/np.sqrt(2)
    def energy(rho,j,S):
        # Real h amplitude (cos), quadrature pi with the opposite derivative phase.
        htrace=u*g*rho/q2
        st=P@S@P-P*np.trace(P@S)/2
        h=P*htrace/2+g*st/(v*q2)
        momentum=1j*g*(np.outer(n,j)+np.outer(j,n))/np.sqrt(q2)
        np.testing.assert_allclose(1j*(momentum@q),-g*j,atol=1e-13)
        np.testing.assert_allclose(q2*np.trace(h)-q@h@q,u*g*rho,atol=1e-13)
        return (u/2*(np.vdot(momentum,momentum).real-abs(np.trace(momentum))**2/2)
                +v/2*np.sum(h*symbols(q,h))-g*np.sum(h*S))
    zero=np.zeros(3)
    s0=np.zeros((3,3))
    dust=(1.,zero,s0)
    d=energy(*dust)
    def beam(e):
        return (1.,e,np.outer(e,e))
    def kernel(a,b):
        ab=[aa+bb for aa,bb in zip(a,b)]
        return (energy(*ab)-energy(*a)-energy(*b))/(2*d)
    beams=[]
    for angle in cfg["beam_cosines"]:
        ray=beam(angle*x+np.sqrt(1-angle**2)*y)
        val=kernel(beam(x),ray)
        np.testing.assert_allclose(val,2*(1-angle)**2,atol=2e-13)
        beams.append(val)
    walls=[energy(1.,zero,p*P)/d for p in cfg["pressures"]]
    np.testing.assert_allclose(walls,1+4*np.array(cfg["pressures"]),atol=1e-13)
    dt=cfg["timestep"]; count=cfg["steps"]
    h=.7*tt+.3*cross; mom=np.zeros((3,3))
    omega=np.sqrt(u*v*q2)
    phase=2*np.arcsin(dt*omega/2)
    for _ in range(count):
        mom-=dt*v*symbols(q,h)/2
        h+=dt*u*(mom-np.eye(3)*np.trace(mom)/2)
        mom-=dt*v*symbols(q,h)/2
    read=np.array([np.sum(h*tt),np.sum(h*cross)])
    np.testing.assert_allclose(read,[.7*np.cos(count*phase),.3*np.cos(count*phase)],atol=1e-12)
    err=real_test(q,k,L)
    assert err<1e-12
    return dict(q=q.tolist(),mode_frequency=omega,staggered_grid_error=err,
                retarded=retarded_kernel(q,x,y,tt,cross,cfg["frequency_ratios"]),
                beams=beams,wall_self=walls,dust_light=kernel(dust,beam(x)),
                pure_flow=energy(0.,x,s0)/d,pure_shear=energy(0.,zero,tt)/d,
                phase_per_step=phase,received_tt=read.tolist(),
                divergence_final=float(np.linalg.norm(mom@q)),
                scalar_constraint_final=q2*np.trace(h)-q@h@q)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
