"""A two-arm local junction: echo phase, held-out quadrature and virtual work."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE/"inputs.json").read_bytes())
RADAR=runpy.run_path(str(HERE/SPEC["radar"]))
N1=np.kron(np.diag([0.,1.,0.]),np.eye(7))
N2=np.kron(np.diag([0.,0.,1.]),np.eye(7))
P6=np.kron(np.eye(3),np.diag([0.,0.,1.,1.,1.,1.,1.]))
INC=math.pi/4
K=SPEC["wavenumber_per_radar_unit"]
VERTICES=np.array(RADAR["SPEC"]["survey_vertices"],float)


def close(a,b,atol=4e-11):
    np.testing.assert_allclose(a,b,atol=atol,rtol=0)


def rounded(val):
    x=round(float(val),10)
    return x if x else 0.


def lengths(q,n):
    pts=VERTICES@(np.eye(3)+q*np.outer(n,n))
    readings=RADAR["clock_survey"](pts)
    lengths=[np.linalg.norm(pts[j]-pts[0]) for j in (1,2)]
    multipliers=2*np.array(SPEC["arm_round_trip_multiplicities_x_y"])
    true=multipliers*lengths
    measured=multipliers*np.sqrt([readings[0,1],readings[0,2]])
    old_area,_,six_areas,_,_=RADAR["reconstruction"](pts)
    close(np.mean(six_areas),old_area*1.5)
    return true,measured,old_area


def laboratory_phase(base, a, b):
    phases=np.exp(-1j*(a*np.diag(N1)+b*np.diag(N2)))
    return phases[:,None]*base*phases.conj()[None,:]


def read(base,duration,source,a,b,d1,d2):
    h=laboratory_phase(base,a,b)
    eig,rot=np.linalg.eigh(h)
    u=(rot*np.exp(-1j*duration*eig))@rot.conj().T
    delta=u@source@u.conj().T-source
    obs=[np.trace(o@delta).real for o in (N1,N2,P6)]
    close(obs[0],-obs[2]/2)
    close(obs[1],-obs[2]/2)
    close(np.trace(h@delta),0)
    close(h@(N1+N2+P6),(N1+N2+P6)@h)
    c=d1*N1+d2*N2
    derivative=-1j*(c@h-h@c)
    # Independent Heisenberg-picture force integral in the spectral basis.
    gaps=eig[:,None]-eig[None,:]
    t_kernel=duration*np.exp(1j*gaps*duration/2)*np.sinc(gaps*duration/(2*np.pi))
    impulse=rot@((rot.conj().T@(-derivative)@rot)*t_kernel)@rot.conj().T
    close(impulse,c-u.conj().T@c@u)
    return obs[2],np.trace(impulse@source).real


def run():
    old=runpy.run_path(str(HERE/SPEC["contact"]))
    gamma,live,_,h,t,_,_=old["prep"]()
    sigma=np.diag([.25,.25,.1,.1,.1,.1,.1])
    src=np.kron(live,sigma)
    ref=np.kron(gamma,sigma)
    q=SPEC["applied_fractional_strain"]
    s0=math.sqrt(2)/36
    result={}
    for key in ("calibration_axis","withheld_axis"):
        n=np.array(SPEC[key])
        close(n@n,1.)
        step=12*K*(n[0]**2-n[1]**2)
        row={}
        for routing in (1,-1):
            derivative=routing*step
            delta,i=read(h,t,src,0,INC,0,derivative)
            close(delta,s0)
            close(i,derivative*s0/2)
            close(read(h,t,ref,0,INC,0,derivative),[0,0])
            balanced=read(h,t,src,-INC/2,INC/2,-derivative/2,derivative/2)
            close(balanced,[s0,0])
            vals=[]
            for frac in (q,-q):
                l,meas,s=lengths(frac,n)
                phi=INC+routing*K*(l[0]-l[1])
                phihat=INC+routing*K*(meas[0]-meas[1])
                real_delta,_=read(h,t,src,0,phi,0,0)
                close(real_delta,np.cos(phi)/18)
                tick=RADAR["SPEC"]["clock_tick"]
                assert abs(real_delta-np.cos(phihat)/18)<(2.5*K*tick+1e-12)/18
                vals.append({"q":frac,"phase_from_radar":rounded(phihat),
                             "six_excess":rounded(real_delta),
                             "shell_area_excess":rounded(s*real_delta/2)})
            # Central derivative of full unitary response with actual strained geometry.
            dsmall=1e-5
            calibration=[]
            for frac in (dsmall,-dsmall):
                true,_,_=lengths(frac,n)
                phi=INC+routing*K*(true[0]-true[1])
                calibration.append(read(h,t,src,0,phi,0,0)[0])
            slope=(calibration[0]-calibration[1])/(2*dsmall)
            close(slope,-s0*derivative,atol=3e-9)
            row[str(routing)]={"six_slope_at_zero":rounded(-s0*derivative),
                               "junction_impulse_over_hbar":rounded(i),
                               "balanced_impulse_over_hbar":rounded(balanced[1]),
                               "finite_signed_extensions":vals}
        result[key]=row
    # At any isotropic dilation Lx=Ly; swapping the physical routes is invisible.
    for scale in [.8,1,1.2]:
        ell=[6*np.linalg.norm(scale*(VERTICES[1]-VERTICES[0])),
             4*np.linalg.norm(scale*(VERTICES[2]-VERTICES[0]))]
        close(ell[0],ell[1])
    base=result["calibration_axis"]["1"]["six_slope_at_zero"]
    held=result["withheld_axis"]["1"]["six_slope_at_zero"]
    close(held/base,-7/25,atol=1e-9)
    a,b=[result["withheld_axis"][str(r)]["finite_signed_extensions"][0]["six_excess"]
         for r in (1,-1)]
    return {"directions":result,"holdout_to_axial_linear_response":"-7/25",
            "finite_holdout_competitor_probability_gap":rounded(abs(a-b)),
            "critical_equal_side_probability_error":rounded(abs(a-b)/2),
            "bare_energy_conserved":True,"force_integral_checked_as_operator":True}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit("1837 results differ")
    else:
        with path.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    print("1837 PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
