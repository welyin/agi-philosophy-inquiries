"""BFSS one-loop in/out determinant, causal phase, recoil and a finite elastic test."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def log_gamma(z):
    # Shift to the right half plane for the Stirling expansion.
    w = z + 18
    coeff = [1/12, -1/360, 1/1260, -1/1680, 1/1188, -691/360360]
    expansion = (w-.5)*cmath.log(w)-w+.5*math.log(2*math.pi)
    for i, value in enumerate(coeff):
        expansion += value/w**(2*i+1)
    return expansion-sum(cmath.log(z+i) for i in range(18))


def independent_phase(eta):
    z = .5j/eta
    # Unit-modulus factor in Douglas et al., just after their Eq. (3.3).
    phase = cmath.phase((2*z+1)/(2*z-1)) + 8*(log_gamma(.5+z)-log_gamma(z)).imag
    return cmath.phase(cmath.exp(1j*phase))


def causal_integral(eta, nodes, weights, rotation):
    ray = cmath.exp(1j*rotation)
    u = (nodes+1)*50*ray
    x = eta*u
    # 8 sin^4(x/2)/sin(x) is stable at x=0, including its BPS cancellations.
    kernel = 8*np.sin(x/2)**4/np.sin(x)
    dkernel = 2*(np.tan(x/2)**2+2*np.sin(x/2)**2)
    measure = 50*ray*weights*np.exp(-u)
    return measure @ (kernel/u), measure @ dkernel


def trajectory_recoil(b,v,nroot,mu):
    coeff = 15*nroot/16
    def derivative(s):
        r, vel = s[:2], s[2:]
        speed_sq = vel @ vel
        distance = np.linalg.norm(r)
        hessian = mu*np.eye(2)+4*coeff/distance**7*(speed_sq*np.eye(2)+2*np.outer(vel,vel))
        rhs = coeff/distance**9*(-7*speed_sq**2*r+28*speed_sq*vel*(r@vel))
        return np.r_[vel,np.linalg.solve(hessian,rhs)]
    def momentum(s):
        r, vel = s[:2], s[2:]
        return (mu+4*coeff*(vel@vel)/np.linalg.norm(r)**7)*vel
    initial = np.array([b,-16*b,0.,v])
    state = initial.copy()
    dt = (32*b/v)/640
    for _ in range(640):
        a=derivative(state)
        b2=derivative(state+dt*a/2)
        c=derivative(state+dt*b2/2)
        d=derivative(state+dt*c)
        state += dt*(a+2*b2+2*c+d)/6
    return (momentum(state)-momentum(initial))[0]


def run(cfg):
    shifts=np.array(cfg["determinant"]["Euclidean_offsets"])
    signs=np.array(cfg["determinant"]["log_Z_coefficients"])
    assert signs.sum()==0 and signs@shifts**2==0 and signs@shifts**4==-24
    nodes,w=leggauss(270)
    alternate,wa=leggauss(190)
    rows=[]
    for sample in cfg["scattering"]:
        b,v=sample["b"],sample["speed"]
        n1,n2=sample["N1"],sample["N2"]
        root=n1*n2
        g2=cfg["g_YM_squared"]
        mu=root/((n1+n2)*g2)
        eta=v/b**2
        phase,deriv=causal_integral(eta,nodes,w,.30)
        independent,independent_d=causal_integral(eta,alternate,wa,.38)
        assert abs(phase-independent)<2e-12 and abs(deriv-independent_d)<3e-11
        assert abs(independent_phase(eta)-phase.real)<4e-13
        q=math.exp(-math.pi/eta)
        im=4*(math.log1p(q)-math.log1p(-q))
        assert abs(im-phase.imag)<3e-13
        h=1e-4*b
        plus=independent_phase(v/(b+h)**2)
        minus=independent_phase(v/(b-h)**2)
        kick=-root*2*eta*deriv.real/b
        assert math.isclose(kick,root*(plus-minus)/(2*h),rel_tol=3e-7)
        leading=-6*root*eta**3/b
        check=trajectory_recoil(b,v,root,mu)
        assert math.isclose(check,leading,rel_tol=.0001)
        real=root*phase.real
        rows.append({"name":sample["name"],"eta":eta,"b":b,"speed":v,"N1":n1,"N2":n2,
          "one_loop_phase":real,"phase_leading":root*eta**3,"relative_to_leading_minus_one":real/(root*eta**3)-1,
          "one_loop_transverse_kick_A":kick,"one_loop_transverse_kick_B":-kick,
          "leading_kick_A":leading,"trajectory_kick_A_in_v4_action":check,
          "phase_gradient_exponent":-b*kick/real,
          "asymptotic_velocity_change_A":kick*g2/n1,"asymptotic_velocity_change_B":-kick*g2/n2,
          "relative_bend":abs(kick)/(mu*v),"angular_momentum":mu*v*b,
          "N_g2_over_b3":(n1+n2)*g2/b**3,"off_diagonal_vacuum_loss":-math.expm1(-2*root*im)})
    reference=rows[0]
    for row in rows:
        row["one_loop_phase_over_calibration"]=row["one_loop_phase"]/reference["one_loop_phase"]
        row["one_loop_impulse_over_calibration"]=row["one_loop_transverse_kick_A"]/reference["one_loop_transverse_kick_A"]
    equality=rows[3]["one_loop_phase"]/rows[2]["one_loop_phase"]
    assert math.isclose(equality,1,rel_tol=3e-14)
    # Null-source contraction at equal transverse speed; same instantaneous r.
    shape=[{"theta":a,"null_tensor_numerator_over_90":(1-math.cos(math.radians(a)))**2}
           for a in cfg["source_phase_ratio_angles"]]
    return {"scattering":rows,"tensor_kinematics_fixed_radius":shape}


def compare(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(compare(a[k],v) for k,v in b.items())
    if isinstance(b,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if isinstance(b,str):
        return a==b
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-21)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.check:
        assert compare(json.loads(path.read_bytes()),result)
        print("3332 BFSS root determinants, recoil, transparency and tensor kinematics checked")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
