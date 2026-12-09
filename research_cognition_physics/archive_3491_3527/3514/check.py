"""Finite charged four-edge routes, each with three temporal Wilson relay sites."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"inputs.json").read_text("utf8"))
spec=importlib.util.spec_from_file_location("wilson3512",ROOT/P["tree"])
OLD=importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)
I=np.eye(2,dtype=complex)
SIG=(np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1]))


def green(x,h):
    den=x*(x*x-2*h*h)
    return (x*x-h*h)/den, h/(x*x-2*h*h), h*h/den


def setup(m,d,fixed=False):
    h=d*P["h_over_d"]
    g2=d*P["matched_arm_strength_squared_over_d"]
    zref=1+(P["calibration_mass"] if fixed else m)
    counter=24*g2*green(d,h)[0]
    return dict(m=m,d=d,h=h,g2=g2,aux=zref+d,counter=counter)


def self_energy(z,p):
    a,b,c=green(p["aux"]-z,p["h"])
    return 24*p["g2"]*a,16*p["g2"]*c,24*p["g2"]*(a*a+b*b+c*c)


def root_bisect(negative,lo,hi,steps=44):
    assert not negative(lo) and negative(hi)
    for _ in range(steps):
        mid=(lo+hi)/2
        if negative(mid):
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def flat_root(p,route=1,spin=1,alpha=0.):
    def lower(z):
        energy,c,_=self_energy(z,p)
        # One named leaf in xy receives an additional internal bond phase alpha.
        return 1+p["m"]+p["counter"]-energy+spin*route*c*math.sin(alpha)/8-z<0
    return root_bisect(lower,.7,p["aux"]-math.sqrt(2)*p["h"]-.01)


def flat(p,route):
    z=flat_root(p)
    se,c,slope=self_energy(z,p)
    bl=1+p["m"]+p["counter"]-self_energy(1/z,p)[0]-1/z
    iz=(1+2/bl)/(z*(1+slope))
    ib=(route*c+2/bl)/(z*(1+slope))
    def energy_at_k(k):
        even=2*np.sin(k/2)**2
        def lower(zz):
            ap=1+p["m"]+p["counter"]+even-self_energy(zz,p)[0]-zz
            am=1+p["m"]+p["counter"]+even-self_energy(1/zz,p)[0]-1/zz
            return ap+math.sin(k)**2/am<0
        return math.log(root_bisect(lower,z*.999,min(z+.15,p["aux"]-math.sqrt(2)*p["h"]-.01)))
    curv=[2*(energy_at_k(k)-math.log(z))/k**2 for k in (.012,.006)]
    kin_extrap=(4*curv[1]-curv[0])/3
    assert abs(kin_extrap-iz)<3e-6
    alpha=P["arm_phase_step"]
    def splitting(a):
        return math.log(flat_root(p,route,-1,a)/flat_root(p,route,1,a))
    measured=(splitting(alpha)-splitting(-alpha))/(2*alpha)
    predicted=-route*c/(4*z*(1+slope))
    assert abs(measured-predicted)<1e-6
    return dict(rest_energy=math.log(z), active_pole_weight=1/(1+slope),
                rest_relay_occupancy=slope/(1+slope), clover_amplitude=route*c,
                inverse_kinetic=iz,inverse_magnetic=ib,g_factor=2*ib/iz,
                flat_finite_k_inverse_kinetic=curv, extrapolated_flat_inverse_kinetic=kin_extrap,
                single_leaf_zero_external_phase_splitting_slope=measured,
                four_leaf_magnetic_part_predicted_from_calibration=-4*measured,
                clover_part_of_inverse_magnetic=route*c/(z*(1+slope)))


def isolated_arc(p):
    """Read actual energies and end-to-end propagation of a disconnected three-site arc."""
    a=p["aux"]*np.eye(3)-p["h"]*(np.eye(3,k=1)+np.eye(3,k=-1))
    eig,v=np.linalg.eigh(a)
    weights=v[0]*v[-1]
    measured=np.sum(weights/(eig-(1+p["m"])))
    assert abs(measured-green(p["d"],p["h"])[2])<3e-14
    times=P["open_arc_read_times"]
    return dict(log_energies=np.log(eig).tolist(), end_to_end_signed_weights=weights.tolist(),
                resolvent_from_spectral_weights=measured, clover_from_two_end_couplers=16*p["g2"]*measured,
                real_time_transfer_probability=[abs(np.dot(weights,np.exp(-1j*t*np.log(eig))))**2 for t in times])


def pole(width,p,route,field,spin,periodic=True):
    cy,py=OLD.background(width,field)
    a0=1+p["m"]+2-cy+p["counter"]
    f=math.sin(field)
    def negative(E):
        z=math.exp(E)
        sp,cp,_=self_energy(z,p)
        sm,cm,_=self_energy(1/z,p)
        a=a0-z-sp-spin*route*cp*f/2
        b=1/z-a0+sm-spin*route*cm*f/2
        diagonal=np.empty(2*width)
        diagonal[0::2]=(a+b)/2-spin*py
        diagonal[1::2]=(a+b)/2+spin*py
        return OLD.negative_count(diagonal,1-(b-a)/2,0,periodic)>width
    hi=min(math.log(p["aux"]-math.sqrt(2)*p["h"]-.02),math.log1p(p["m"])+.8)
    return root_bisect(negative,0.,hi,40)


def line(width,p,route,field,periodic=True):
    plus=pole(width,p,route,field,1,periodic)
    minus=pole(width,p,route,field,-1,periodic)
    return dict(plus=plus,minus=minus,gap=minus-plus,magnetic_difference=(minus-plus)/field)


def full_slice(width,p,route,field):
    """Explicit upper/lower slice matrices. For the outer leaves the guide extends past the active strip."""
    n=2*37*width
    a=np.eye(n,dtype=complex)*p["aux"]
    o=np.zeros_like(a)
    def sl(index):
        return slice(2*index,2*index+2)
    def bond(src,dst,mat):
        a[sl(dst),sl(src)]+=mat
        a[sl(src),sl(dst)]+=mat.conj().T
    axes=np.eye(3,dtype=int)
    for i in range(width):
        root=37*i
        position=np.array([i-(width-1)//2,0,0])
        phase=field*position[0]
        a[sl(root),sl(root)]=(1+p["m"]+p["counter"]+2-np.cos(phase))*I
        o[sl(root),sl(root)]=-1j*SIG[1]*np.sin(phase)
        if i+1<width:
            nxt=root+37
            bond(root,nxt,-I/2)
            o[sl(root),sl(nxt)]=SIG[0]/2
            o[sl(nxt),sl(root)]=-SIG[0]/2
        leaf=0
        for j,k,normal in ((0,1,2),(1,2,0),(2,0,1)):
            oriented=(axes[j],axes[k],-axes[j],-axes[k])
            for start in range(4):
                ids=[root,root+1+3*leaf,root+2+3*leaf,root+3+3*leaf,root]
                pos=position.copy()
                for t in range(4):
                    step=oriented[(start+t)%4]
                    peierls=np.exp(-1j*field*pos[0]*step[1])
                    value=-math.sqrt(p["g2"])*I if t in (0,3) else -p["h"]*I
                    if t==3:
                        value=value@(1j*route*SIG[normal])
                    bond(ids[t],ids[t+1],peierls*value)
                    pos+=step
                assert np.array_equal(pos,position)
                leaf+=1
    vals=np.linalg.eigvalsh(a)
    ai=np.linalg.inv(a)
    transfer=np.block([[a+o.conj().T@ai@o,-o.conj().T@ai],[-ai@o,ai]])
    levels,vectors=np.linalg.eigh(transfer)
    assert vals[0]>0 and levels[0]>0 and np.sum(levels<1)==n
    root_idx=np.array([2*37*i+spin for i in range(width) for spin in (0,1)])
    root_weight=np.abs(vectors[root_idx,n])**2
    partner_weight=np.abs(vectors[n+root_idx,n])**2
    spin_sign=np.tile([1,-1],width)
    tag=float(spin_sign@(root_weight-partner_weight)/sum(root_weight+partner_weight))
    return float(math.log(levels[n])),float(vals[0]),float(levels[0]),tag


def run():
    examples={}
    calref=P["calibration_mass"]
    for d in P["relay_detunings"]:
        rows={}
        for m in P["masses"]:
            p=setup(m,d)
            states={}
            for route in P["routings"]:
                center=flat(p,route)
                assert abs(center["clover_amplitude"]-route)<2e-10
                assert abs(center["rest_energy"]-math.log1p(m))<2e-12
                results=[line(n,p,route,2*np.pi/n) for n in P["magnetic_periods"]]
                q=2*np.pi/np.array(P["magnetic_periods"],float)
                coeff=[np.prod([-bk/(bj-bk) for k,bk in enumerate(q) if k!=j]) for j,bj in enumerate(q)]
                extrap=float(np.dot(coeff,[v["magnetic_difference"] for v in results]))
                assert abs(extrap-center["inverse_magnetic"])<.001
                b,g,db=(P[key] for key in ("actuator_field","actuator_field_per_displacement","actuator_field_step"))
                values=[line(P["actuator_strip"],p,route,b+step,False) for step in (-db,0,db)]
                force=-g*(values[2]["gap"]-values[0]["gap"])/(2*db)
                states[str(route)]=dict(flat=center, actual_uniform_flux=results,
                                        extrapolated_inverse_magnetic=extrap, finite_strip_gap=values[1]["gap"],
                                        finite_strip_spin_force_change=force,
                                        reversible_extra_spin_work_on_upward_field=values[2]["gap"]-values[1]["gap"])
            rows[str(m)]=states
        p=setup(calref,d)
        default=rows[str(calref)]["1"]["flat"]
        z=flat_root(p)
        c=self_energy(z,p)[1]
        unlike=default["inverse_magnetic"]-.5*c*default["active_pole_weight"]/z
        alternate=line(P["actuator_strip"],p,.5,P["actuator_field"],False)
        examples[str(d)]=dict(counter=setup(calref,d)["counter"],contact_amplitude=math.sqrt(setup(calref,d)["g2"]),
                              samples=rows, fixed_high_sites={str(m):flat(setup(m,d,True),1)
                                                             for m in P["masses"]},
                              independently_open_arc=isolated_arc(p),
                              one_unexamined_reversed_xy_leaf=dict(
                                  single_named_leaf_phase_slope=default["single_leaf_zero_external_phase_splitting_slope"],
                                  effective_xy_clover=c/2,inverse_magnetic=unlike,
                                  finite_strip_gap=alternate["gap"]))
    dense=P["full_matrix"]
    p=setup(dense["mass"],dense["d"])
    tests={}
    for route in P["routings"]:
        lowest,spatial,transfer,tag=full_slice(dense["width"],p,route,dense["B"])
        row=line(dense["width"],p,route,dense["B"],False)
        err=lowest-min(row["plus"],row["minus"])
        assert abs(err)<2e-10, (lowest,row,err)
        assert abs(tag-np.sign(row["minus"]-row["plus"]))<1e-10
        tests[str(route)]=dict(full_pole=lowest, projected_poles=[row["plus"],row["minus"]],difference=err,
                               min_spatial_eigenvalue=spatial,min_transfer_eigenvalue=transfer,
                               observed_root_spin_tag=tag)
    return dict(relays=examples,uncompressed_spatial_test=tests)


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=8e-8,rel_tol=4e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=ROOT/"results.json"
    if args.check:
        assert close(result,json.loads(path.read_text("utf8"))),"3514 mismatch"
        print("3514 finite physical routes, positive transfer and recoil checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
