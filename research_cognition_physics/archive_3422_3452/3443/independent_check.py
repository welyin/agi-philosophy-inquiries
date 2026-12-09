"""Full retarded circular world sheet, including off-axis derivatives."""
import argparse
import functools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SIGN = np.array([-1., 1., 1., 1.])


def response(point, phases, step):
    theta = 2*math.pi*np.arange(phases)/phases
    radial = np.column_stack((np.cos(theta),np.sin(theta),np.zeros(phases)))
    tangent = np.column_stack((-np.sin(theta),np.cos(theta),np.zeros(phases)))
    zero = (0,0,0,0)

    @functools.lru_cache(None)
    def field(offset):
        t,*where = np.array(point) + step*np.array(offset)
        dot = radial @ where
        r2 = np.dot(where,where)
        tau = t-np.sqrt(1+r2-2*dot)
        for _ in range(7):
            r, v = np.cos(tau), -np.sin(tau)
            s = np.sqrt(r*r+r2-2*r*dot)
            tau -= (tau+s-t)/(1+v*(r-dot)/s)
        r,v = np.cos(tau),-np.sin(tau)
        s = np.sqrt(r*r+r2-2*r*dot)
        assert max(abs(tau+s-t))<2e-14 and max(abs(tau))<1.3
        weights = 4/(phases*(s+v*(r-dot)))
        # T_{ab}=u_a u_b - l_a l_b for this world-sheet parameter.
        u = np.column_stack((-np.ones(phases),v[:,None]*radial))
        ell = np.column_stack((np.zeros(phases),r[:,None]*tangent))
        trace_reverse = (u.T*weights)@u - (ell.T*weights)@ell
        h = trace_reverse-.5*np.diag(SIGN)*np.dot(SIGN,np.diag(trace_reverse))
        return h,trace_reverse,[min(tau),max(tau)]

    def at(*shifts):
        index=[0]*4
        for j,n in shifts:
            index[j]+=n
        return field(tuple(index))

    def second(i,j,a,b,scale):
        if i==j:
            total=at((i,scale))[0][a,b]+at((i,-scale))[0][a,b]-2*field(zero)[0][a,b]
            return total/(step*scale)**2
        total=sum(m*n*at((i,m*scale),(j,n*scale))[0][a,b]
                  for m in (-1,1) for n in (-1,1))
        return total/(4*(step*scale)**2)

    def d2(i,j,a,b):
        return (4*second(i,j,a,b,1)-second(i,j,a,b,2))/3

    tensor = np.empty((3,3))
    for i in (1,2,3):
        for j in range(i,4):
            tensor[i-1,j-1]=tensor[j-1,i-1]=.5*(d2(0,i,0,j)+d2(0,j,0,i)-d2(i,j,0,0)-d2(0,0,i,j))
    gauge=np.zeros(4)
    for i in range(4):
        gauge+=SIGN[i]*(8*(at((i,1))[1][i]-at((i,-1))[1][i])
                        -at((i,2))[1][i]+at((i,-2))[1][i])/(12*step)
    assert abs(np.trace(tensor))<2e-7 and max(abs(gauge))<3e-8
    return tensor,field(zero)[2]


def compute(phases, step, order):
    tmid=math.sqrt(2)
    points = {"axial_turnaround_lightcone":(tmid,0,0,1),
              "off_axis_turnaround_reference":(tmid,.4,0,1),
              "axis_emitted_earlier":(-.3+math.hypot(math.cos(.3),1),0,0,1),
              "axis_emitted_later":(.3+math.hypot(math.cos(.3),1),0,0,1)}
    output = {}
    for name,event in points.items():
        tens,window=response(event,phases,step)
        output[name]={"E_xx":tens[0,0],"E_yy":tens[1,1],"E_zz":tens[2,2],"E_xz":tens[0,2],
                      "source_time_range":window}
    # Initially comoving infinitesimal +z separation, measured in a freely transported triad.
    span=.2
    nodes,ws=np.polynomial.legendre.leggauss(order)
    integrated=np.zeros(3)
    windows=[]
    for y,w in zip(nodes,ws):
        t=tmid+span*y/2
        tens,ret=response((t,.4,0,1),phases,step)
        integrated-=span/2*w*(tmid+span/2-t)*tens[:,2]
        windows+=ret
    output["finite_time_off_axis"]={"time_span":span,"delta_x_over_arm":integrated[0],
                                     "delta_z_over_arm":integrated[2],
                                     "quadrature_node_emission_times":[min(windows),max(windows)]}
    return output


def close(a,b,tol):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k],tol) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y,tol) for x,y in zip(a,b))
    return abs(a-b)<tol


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    coarse=compute(48,.002,6)
    fine=compute(96,.0015,10)
    # Quadrature nodes approach endpoints at different rates.
    for data in (coarse,fine):
        del data["finite_time_off_axis"]["quadrature_node_emission_times"]
    assert close(coarse,fine,2e-7)
    assert abs(fine["axial_turnaround_lightcone"]["E_zz"]+math.sqrt(2))<2e-7
    path=HERE/"independent_results.json"
    if args.check:
        assert close(fine,json.loads(path.read_text(encoding="utf-8")),2e-7)
        print("3443 independent OK: full retarded source, exterior Ricci, transverse and cross tides")
    else:
        path.write_text(json.dumps(fine,indent=2)+"\n",encoding="utf-8")
