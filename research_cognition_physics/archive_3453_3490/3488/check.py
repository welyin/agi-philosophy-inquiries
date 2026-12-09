"""Induced electric and magnetic terms on the two registered strain handles."""

import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
ROOT=json.loads((HERE/P["material"]).read_text(encoding="utf-8"))[-1]["root"]
HANDLES=json.loads((HERE/P["registered_handles"]).read_text(encoding="utf-8"))
A,B=HANDLES["first_signed_harmonic"],HANDLES["third_signed_harmonic"]
SIGMA=np.array([1.,-1.,0.])
MASSES=ROOT["masses"]
AXES="xyz"


def kernels(u,gamma,n):
    # Squared axial sine bands and squared current vertices are even and pi-periodic.
    k=(np.arange(n)+.5)*math.pi/(2*n)
    f,vertex=[],[]
    lengths=np.exp(SIGMA*u)
    aa=A*np.exp(-gamma[0]*(lengths-1))
    bb=B*np.exp(-gamma[1]*(lengths-1))
    for i in range(3):
        shape=[1,1,1]
        shape[i]=-1
        f.append((aa[i]*np.sin(k)+bb[i]*np.sin(3*k)).reshape(shape))
        vertex.append((aa[i]*np.cos(k)+3*bb[i]*np.cos(3*k)).reshape(shape))
    dtype=np.result_type(u,float)
    eps=np.zeros(3,dtype=dtype)
    mag=np.zeros(3,dtype=dtype)
    ac=np.zeros(3,dtype=dtype)
    for mass in MASSES:
        e2=mass**2+sum(fi**2 for fi in f)
        base=1/(4*e2*np.sqrt(e2))
        for i in range(3):
            a,b=(i+1)%3,(i+2)%3
            electric=base*vertex[i]**2*(1-f[i]**2/e2)
            eps[i]+=electric.mean()
            ac[i]+=(electric/(1-P["ac_frequency"]**2/(4*e2))).mean()
            mag[i]+=(base*(vertex[a]*vertex[b])**2*
                     (1-5*(f[a]*f[b]/e2)**2)).mean()
    return np.vstack((eps,mag,ac,(aa+3*bb)**2))


def strain_coefficients(gamma,n):
    plain=kernels(0.,gamma,n)
    tiny=1.e-18
    slope=kernels(1j*tiny,gamma,n).imag/(tiny*plain)
    assert np.max(abs(slope[:,0]+slope[:,1]))<3.e-13
    assert np.max(abs(slope[:,2]))<3.e-13
    return slope[:,0]


def finite(u,gamma,n):
    eps,mag,ac,cm=kernels(u,gamma,n)
    scale=np.exp(2*SIGMA*u)
    result={"log_strain":u,"index_electric":eps.tolist(),"index_magnetic_normal":mag.tolist(),
            "lab_electric":(eps*scale).tolist(),"lab_magnetic_normal":(mag/scale).tolist(),
            "lab_ac_coefficient":(ac*scale).tolist(),
            "index_matter_speed_squared":cm.tolist(),"lab_matter_speed_squared":(cm*scale).tolist(),
            "transverse":[]}
    for i in range(3):
        for j in range(3):
            if i==j:
                continue
            normal=3-i-j
            ci=mag[normal]/eps[j]
            result["transverse"].append({"propagation":AXES[i],"electric_polarization":AXES[j],
                    "index_speed_squared":float(ci),"lab_speed_squared":float(scale[i]*ci),
                    "squared_speed_ratio_to_matter":float(ci/cm[i])})
    return result


def evaluate(n):
    zero=kernels(0.,[0,0],n)[:,0]
    # Columns are responses to unit changes of each logarithmic length slope.
    derivative=np.stack([strain_coefficients([1,0],n),strain_coefficients([0,1],n)],axis=1)
    electric,magnetic,_,matter=derivative
    match_matrix=np.vstack((electric-matter,-magnetic-matter))
    soft=-matter/2
    candidates={}
    for label,extra in (("soft_and_equal_x_Ey",match_matrix[0]),
                        ("soft_and_equal_x_Ez",match_matrix[1]),
                        ("soft_and_no_birefringence",electric+magnetic)):
        trial=np.linalg.solve(np.vstack((soft,extra)),[1.,0.])
        candidates[label]={"gamma":trial.tolist(),
                           "remaining_x_relative_squared_speed_slopes":(match_matrix@trial).tolist()}
    devices={}
    for name,h in HANDLES["devices"].items():
        gamma=np.array([h["gamma_1"],h["gamma_3"]])
        e,b,ac,m=derivative@gamma
        assert abs(m+2)<2.e-13
        ratios={}
        for i in range(3):
            for j in range(3):
                if i!=j:
                    normal=3-i-j
                    ratios[AXES[i]+"_E"+AXES[j]]=float(b*SIGMA[normal]-e*SIGMA[j]-m*SIGMA[i])
        item={"gamma":gamma.tolist(),"index_log_slope_electric_x":float(e),
              "index_log_slope_magnetic_normal_x":float(b),
              "lab_squared_matter_speed_x_log_slope":float(m+2),
              "lab_ac_x_log_slope":float(ac+2),
              "relative_squared_speed_log_slopes":ratios}
        if n==P["quadrature_points_on_positive_quarter_zone"][-1]:
            step=P["derivative_step"]
            direct=(kernels(step,gamma,n)-kernels(-step,gamma,n))/(2*step*zero[:,None])
            assert np.max(abs(direct[:,0]-derivative@gamma))<3.e-8
            item["finite"]=[finite(sign*P["test_log_strain"],gamma,n) for sign in (-1,1)]
        devices[name]=item
    return {"nodes_per_quarter_axis":n,"bare_eps_mag_ac_c2":zero.tolist(),
            "log_derivatives_by_gamma_electric_magnetic_ac_speed":derivative.tolist(),
            "two_independent_relative_slope_rows":match_matrix.tolist(),
            "row_determinant":float(np.linalg.det(match_matrix)),
            "singular_values":np.linalg.svd(match_matrix,compute_uv=False).tolist(),
            "partial_calibrations":candidates,"handles":devices}


def determinant_certificate():
    """Outward intervals and a periodic-strip bound on the infinite-volume integrals."""
    old=runpy.run_path(str(HERE.parent/"../archive_3387_3421/3417"/"independent_check.py"))
    interval=old["I"]
    grid=old["Grid"](320)
    one,two,three,four,five=[interval(float(n)) for n in range(1,6)]
    a,b=(interval(v-1.e-9,v+1.e-9) for v in (A,B))
    t=grid.t
    sin3_ratio=three+-(four*t)
    cos3_ratio=one+-(four*t)
    amp=a+b*sin3_ratio
    deriv=a+three*b*cos3_ratio
    x=t*amp*amp
    vertex=(one+-t)*deriv*deriv
    xx,yy,zz=[x.axis(i) for i in range(3)]
    gx,gy,gz=[vertex.axis(i) for i in range(3)]
    def average(obj,cap):
        # Reuse archive's 256-node error normalization at n=320 (exp(38.4)-1 > 4e16).
        return grid.integral(obj,cap*(2.e13/4.e16))
    matrix=[]
    for which in (0,1):
        amp_change=-a if which==0 else -(b*sin3_ratio)
        deriv_change=-a if which==0 else -(three*b*cos3_ratio)
        xp=two*t*amp*amp_change
        gp=two*(one+-t)*deriv*deriv_change
        xp0,yp=xp.axis(0),-xp.axis(1)
        gxp,gyp=gp.axis(0),-gp.axis(1)
        eps,mag,ep,mp=[interval(0.) for _ in range(4)]
        for mass in MASSES:
            m=interval(mass-1.e-9,mass+1.e-9)
            w=m*m+xx+yy+zz
            iw=w.reciprocal()
            pref=interval(.25)*iw*w.sqrt().reciprocal()
            dw=(xp0+yp)*iw
            px,py,pz=xx*iw,yy*iw,zz*iw
            dpx=xp0*iw+-(px*dw)
            dpy=yp*iw+-(py*dw)
            dpz=-(pz*dw)
            electric=gx*(one+-px)
            magnetic=gy*gz*(one+-(five*py*pz))
            de=gxp*(one+-px)+-(gx*dpx)+-(interval(1.5)*dw*electric)
            dm=gyp*gz*(one+-(five*py*pz))+-(five*gy*gz*(dpy*pz+py*dpz))+-(interval(1.5)*dw*magnetic)
            eps+=average(pref*electric,5.e3)
            mag+=average(pref*magnetic,1.e7)
            ep+=average(pref*de,4.e6)
            mp+=average(pref*dm,2.e10)
        matter=-(two*(a if which==0 else three*b)*(a+three*b).reciprocal())
        matrix.append((ep*eps.reciprocal()+-matter,-(mp*mag.reciprocal())+-matter))
    det=matrix[0][0]*matrix[1][1]+-(matrix[0][1]*matrix[1][0])
    assert det.hi < -.02
    return {"enclosed_fixed_amplitudes_and_masses_radius":1.e-9,"periodic_nodes_full_axis":320,
            "one_coordinate_complex_strip":.12,
            "row_intervals":[[matrix[j][i].as_list() for j in range(2)] for i in range(2)],
            "determinant_enclosure":det.as_list()}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=3.e-10,abs_tol=2.e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result=[evaluate(n) for n in P["quadrature_points_on_positive_quarter_zone"]]
    result[-1]["continuous_BZ_certificate"]=determinant_certificate()
    file=HERE/"results.json"
    if cli.parse_args().check:
        assert close(result,json.loads(file.read_text(encoding="utf-8")))
        print("3488 transverse strain and response checks passed")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
