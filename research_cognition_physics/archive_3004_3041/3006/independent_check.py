"""Full finite torus half-region energy readout for a four-site packet."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE=Path(__file__).resolve().parent


def wave_test(n, mass, effective_shear, t):
    # The detector sums over y,z, so those momenta cannot interfere.
    k=2*np.pi*np.arange(n)/n
    fx=(1+np.exp(-1j*k))/math.sqrt(2*n)
    fy=(1+1j*np.exp(-1j*k))/math.sqrt(2*n)
    cuts=np.arange(1, n//2+1)
    proj=sum(np.exp(1j*(k[None,:]-k[:,None])*x) for x in cuts)/n
    weight_x=fx.conj()[:,None]*proj*fx[None,:]
    p_sum=0j
    en_sum=0j
    derivative=0j
    sx=np.sin(k)
    for iy in range(n):
        sy=math.sin(k[iy])
        v=sx+effective_shear*sy
        # d(v)=(v,sqrt(1-s^2)sin ky,sin kz,m), using four Clifford generators.
        common=(1-effective_shear**2)*sy**2 + np.sin(k)**2 + mass**2
        eq=v[:,None]**2+common[None,:]
        energy=np.sqrt(eq)
        c=np.cos(t*energy)
        f=np.sin(t*energy)/energy
        inner=v[:,None,None]*v[None,:,None]+common[None,None,:]
        utr=c[:,None,:]*c[None,:,:]+inner*f[:,None,:]*f[None,:,:]
        # Trace(U_a^dag (h_a+h_b) U_b)/(2*4), the last 4 from the initial orbital I/4.
        etr=0.5j*((eq[:,None,:]+inner)*f[:,None,:]*c[None,:,:]-
                  (eq[None,:,:]+inner)*c[:,None,:]*f[None,:,:])
        j0=.5j*(eq[:,None,:]-eq[None,:,:])
        wt=abs(fy[iy])**2/n
        p_sum+= wt*np.sum(weight_x*utr.sum(axis=2))
        en_sum+=wt*np.sum(weight_x*etr.sum(axis=2))
        derivative+=wt*np.sum(weight_x*j0.sum(axis=2))
    assert max(abs(x.imag) for x in (p_sum,en_sum,derivative)) < 1e-12
    np.testing.assert_allclose(derivative.real,effective_shear/4,atol=2e-12)
    return {"half_number":float(p_sum.real),"carrier_subtracted_half_energy":float(en_sum.real),
            "full_half_energy_at_carrier_5":float(en_sum.real+5*p_sum.real),
            "at_launch_derivative":float(derivative.real)}


def calculate():
    inp=json.loads((HERE/"inputs.json").read_bytes())
    assert inp["lattice_sites_per_axis"]==48 and inp["carrier_baseline_in_J"]==5
    out={}
    for m,sign in [(1,1),(2,-1),(2.5,1)]:
        for key,skew in [("common",0.),("rival",inp["rival_shear"]*sign)]:
            rows={str(t):wave_test(48,m,skew,t) for t in (0.,.25)}
            np.testing.assert_allclose(rows["0.0"]["half_number"],.5,atol=1e-12)
            contrast=rows["0.25"]["carrier_subtracted_half_energy"]-rows["0.0"]["carrier_subtracted_half_energy"]
            # Reflect y about its initial midpoint. In the common material the
            # orbital trace is reflection invariant; in the sheared material
            # reflecting both x and y gives the opposite side and opposite sign.
            if skew==0:
                assert abs(contrast) < 2e-12
            else:
                assert contrast*sign > .014
            out[f"mass_{m:g}_{key}"]={"positive_y_launch":rows, "energy_change":contrast}
    # A separate finite local stencil checks the sign and the trace result
    # without momentum-space current conventions. The 8^3 auxiliary mesh is
    # used only at t=0, before either periodic boundary can be reached.
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    z=np.diag([1,-1])
    abc=[np.kron(x,s) for s in (x,y,z)]
    beta=np.kron(z,np.eye(2))
    for skew in (0.,.3,-.3):
        mats=[abc[0],math.sqrt(1-skew**2)*abc[1]+skew*abc[0],abc[2]]
        psi=np.zeros((8,8,8,4,4),complex)
        for xx in (0,1):
            for yy in (0,1):
                psi[xx,yy,0]=1j**yy*np.eye(4)/2
        def apply(psi):
            out=beta@psi
            for i,m in enumerate(mats):
                out=out+m@(np.roll(psi,-1,i)-np.roll(psi,1,i))/(2j)
            return out
        selected=psi.copy()
        selected[[0,5,6,7]]=0
        # <h^2 P> and its adjoint differ by a purely imaginary number.
        z0=np.vdot(apply(apply(psi)),selected)/4
        np.testing.assert_allclose(-z0.imag,skew/4,atol=2e-13)
    # The sign of one actual registered hopping matrix can change with its
    # square unchanged. The internal preparation and the position counter are fixed.
    q=2*np.pi*np.arange(48)/48
    sn=np.sin(q)
    gx,gy,gz=np.meshgrid(sn,sn,sn,indexing="ij",sparse=True)
    scalar=((1+np.exp(-1j*q))[:,None,None]*(1+1j*np.exp(-1j*q))[None,:,None]/
            (2*48**1.5))
    energy=np.sqrt(1+gx**2+gy**2+gz**2)
    probe=np.ones(4)/2
    counts={}
    for sign in (1,-1):
        acted=(beta@probe+sign*gx[...,None]*(abc[0]@probe)+
               gy[...,None]*(abc[1]@probe)+gz[...,None]*(abc[2]@probe))
        spectrum=scalar[...,None]*(np.cos(.25*energy)[...,None]*probe-
                                   1j*(np.sin(.25*energy)/energy)[...,None]*acted)
        pos=np.fft.ifft(spectrum,axis=0,norm="ortho")
        np.testing.assert_allclose(np.sum(np.abs(pos)**2),1,atol=2e-13)
        counts[str(sign)]=float(np.sum(np.abs(pos[1:25])**2))
    np.testing.assert_allclose(sum(counts.values()),1,atol=2e-12)
    assert counts["1"]-counts["-1"]>.20
    return {"half_region_indices":"x=1,...,24 on 0,...,47", "station":out,
            "same_squared_dispersion_fixed_alpha_x_plus_probe_number_at_Tquarter":counts,
            "one_snapshot_conditional_absolute_errors":{"energy_J":0.0005,"number":0.0001},
            "two_snapshot_subtracted_change_bound_J":.002}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,abs_tol=4e-12,rel_tol=2e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    m=cli.add_mutually_exclusive_group()
    m.add_argument("--check",action="store_true")
    m.add_argument("--write",action="store_true")
    args=cli.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf8")
    elif not equal(result,json.loads(path.read_text(encoding="utf8"))):
        raise SystemExit("Finite-packet independent check did not reproduce saved readouts")
    else:
        print("3006 independent: finite packet, regional energy, three masses and local stencils verified")
