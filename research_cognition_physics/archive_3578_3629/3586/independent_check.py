"""A shared horizontal interface in a triangular node/edge/face exchange array."""
import json
import sys
from math import acos, asin, degrees, exp, pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OMEGA = sqrt(exp(1))
STRETCH = 1.36


def gamma(length):
    return OMEGA*length*exp(-length**2/2)


def medium(a, stretch):
    height = sqrt(3)*a*stretch/2
    horizontal, diagonal = gamma(a), gamma(np.hypot(a/2,height))
    lh, ld = diagonal**2/OMEGA, horizontal*diagonal/OMEGA
    p = 2*(ld/lh)**2
    mass = 1/lh**2
    spring = 2*diagonal**2
    stiffness = p/(p+1)
    return {"height":height,"horizontal_gamma":horizontal,"diagonal_gamma":diagonal,
            "K_node":spring,"p":p,"mass_face_scalar":mass,
            "c_node_physical":height*sqrt(spring),
            "c_face_physical":height*sqrt(stiffness/(2*mass)),
            "impedance_node":sqrt(spring),"impedance_face":sqrt(2*mass*stiffness)}


def solve_interface(omega, left, right, use_face):
    if use_face:
        def medium_wave(m):
            p = m["p"]
            d = p+1-m["mass_face_scalar"]*omega**2
            k = acos((d*d-p*p-1)/(2*p))
            b = (p+np.exp(1j*k))/d
            z = b*np.exp(-1j*k)
            return k,z
        kl,zl = medium_wave(left)
        kr,zr = medium_wave(right)
        reflected = (zr-zl)/(zl.conjugate()-zr)
        flux_ratio = zr.imag/zl.imag
    else:
        sl,sr = left["K_node"],right["K_node"]
        kl,kr = 2*asin(omega/(2*sqrt(sl))),2*asin(omega/(2*sqrt(sr)))
        boundary = sr*(1-np.exp(1j*kr))-omega**2
        reflected = -(sl*(1-np.exp(-1j*kl))+boundary)/(sl*(1-np.exp(1j*kl))+boundary)
        flux_ratio = sr*np.sin(kr)/(sl*np.sin(kl))
    transmitted = 1+reflected
    R,T = abs(reflected)**2,flux_ratio*abs(transmitted)**2
    assert abs(1-R-T)<5e-12
    return {"k_left_k_right_rad_per_row":[kl,kr],"reflection_real_imag":[reflected.real,reflected.imag],
            "phase_deg":degrees(np.angle(reflected)),"R":R,"T":T,
            "intensity_at_extrapolated_interface_over_incoming":abs(transmitted)**2}


def graph_check(a):
    # Actual finite 3x8 torus. Interface at row zero, and its inverse at row four.
    width,height = 3,8
    n = width*height
    site = lambda i,j: (i%width)+width*(j%height)
    B = np.zeros((3*n,n))
    gamma_edge = np.empty(3*n)
    C = np.zeros((2*n,3*n))
    for j in range(height):
        m = medium(a,1 if j<4 else STRETCH)
        for i in range(width):
            v = site(i,j)
            for idx,(di,dj) in enumerate([(1,0),(0,1),(-1,1)]):
                edge = 3*v+idx
                amp = m["horizontal_gamma"] if idx==0 else m["diagonal_gamma"]
                gamma_edge[edge]=amp
                B[edge,site(i+di,j+dj)] = amp
                B[edge,v] = -amp
    for j in range(height):
        for i in range(width):
            v=site(i,j)
            for kind,edges,sign in [(0,[3*v,3*site(i+1,j)+2,3*v+1],[1,1,-1]),
                                    (1,[3*site(i+1,j)+1,3*site(i,j+1),3*site(i+1,j)+2],[1,-1,-1])]:
                local = gamma_edge[edges]
                C[2*v+kind,edges]=np.array(sign)*local.prod()/(OMEGA*local)
    collision = C@B
    h=np.zeros((6*n,6*n))
    h[n:4*n,:n] = B
    h[4*n:,n:4*n] = C
    h+=h.T.copy()
    vals,vecs=np.linalg.eigh(h)
    times = (0.5,2.,10.)
    mixed = []
    for time in times:
        U=(vecs*np.exp(-1j*time*vals))@vecs.T
        mixed.append(float(np.max(np.abs(U[4*n:,:n]))))
    # Same beam, deactivate just one actual face arm near an interface.
    C[0,np.flatnonzero(C[0])[0]]=0
    h[4*n:,n:4*n] = C
    h[n:4*n,4*n:] = C.T
    vals,vecs=np.linalg.eigh(h)
    v=0
    arm = int(np.argmax(np.abs((C@B)[0])))
    signal = []
    for time in times:
        amp=(vecs[4*n+v]*vecs[arm])@np.exp(-1j*time*vals)
        signal.append(abs(amp)**2)
    return {"max_abs_CB":float(np.max(np.abs(collision))),
            "max_node_to_face_amplitudes":mixed,"times":list(times),
            "one_disabled_arm_node_to_its_face_probability":signal,
            "selected_source_node":arm}


def support(a):
    """Forces in the original saturated solid, per horizontal period."""
    base=a*sqrt(3)/2
    height=np.array([base]*4+[base*STRETCH]*4)
    def material(h,return_stiffness=False):
        diag=np.hypot(a/2,h)
        radii=np.array([np.full(8,a),diag,np.roll(diag,1)])
        u=np.e*radii**2*np.exp(-radii**2)
        t=OMEGA*np.exp(-4*radii**2)
        det=np.sqrt(1+8*u.sum(axis=0))
        if return_stiffness:
            up=2*u*(1/radii-radii)
            upp=u*((2/radii-2*radii)**2-2/radii**2-2)
            tangential=(-8*radii*t-up/det)/radii
            radial=t*(64*radii**2-8)-upp/det
            return float(radial.min()),float(tangential.min())
        return (2*t.sum(axis=0)+(1-det)/2).sum()
    eps=1.e-5
    traction=np.array([(material(height+eps*x)-material(height-eps*x))/(2*eps)
                       for x in np.eye(8)])
    assert abs(traction.mean())>0
    w=material(height)-material(np.full(8,base))
    kr,kt=material(height,True)
    assert kr>0 and kt>-1e-12
    return {"empty_probe_preparation_work_per_eight_rows":w,
            "holding_vertical_force_per_row_per_horizontal_repeat":(np.roll(traction,1)-traction).tolist(),
            "normal_tension_in_each_interval":traction.tolist(),
            "min_radial_and_tangential_local_coefficients":[kr,kt]}


def compute():
    previous = json.loads((HERE/"../3578/results.json").read_bytes())
    spacing = previous["selected_spacing_in_s"]
    left,right = medium(spacing,1),medium(spacing,STRETCH)
    out = {}
    for name in ("node","face"):
        zl,zr=left["impedance_"+name],right["impedance_"+name]
        limit=(zl-zr)/(zl+zr)
        rows={str(w):solve_interface(w,left,right,name=="face") for w in (0.04,0.08,0.12)}
        assert abs(rows["0.04"]["reflection_real_imag"][0]-limit)<.003
        out[name]={"low_frequency_reflection":limit,"finite_frequency_scattering":rows}
    return {"right_height_stretch":STRETCH,"left":left,"right":right,"channel_scattering":out,
            "bare_material_support":support(spacing),"torus":graph_check(spacing)}


def check(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            check(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for u,v in zip(x,y):
            check(u,v)
    else:
        np.testing.assert_allclose(x,y,rtol=3e-8,atol=2e-11)


if __name__=="__main__":
    data=compute()
    target=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(data,json.loads(target.read_bytes()))
        print("3586 independent OK")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
