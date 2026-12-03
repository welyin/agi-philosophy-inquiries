"""Heat seen by the identified boundary cells of the four-sector exchange."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
J=math.log(2)
E=math.log(2.5)
B=F(13,34)
ENDS=((0,1),(1,2),(2,3),(3,0))


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def material(x):
    y=(1+F(16,5)*x)*F(13,5)/((1+F(8,5)*x)*F(21,5))
    q0=16*x/(5+16*x)
    q1=8*x/(5+8*x)
    pi=[(1-B)*(1-q0),(1-B)*q0,B*q1,B*(1-q1)]
    return y,pi


def edge_rates(x):
    y,_=material(x)
    odds=[2*x/5,y/5,x/5,2*y/5]
    rates=[]
    for e,r in enumerate(odds):
        up=r/(1+r)
        down=(1-up)*(F(1,8) if e in (0,2) else F(2,5))
        # Edges 2 and 3 follow the clockwise orientation, opposite to the upward transition.
        rates.append((up,down) if e<2 else (down,up))
    return rates


def current(p,rates,opportunities):
    return [w*(p[i]*f-p[j]*b) for (i,j),(f,b),w in zip(ENDS,rates,opportunities)]


def advance(p,flow):
    return [p[i]+flow[(i-1)%4]-flow[i] for i in range(4)]


def flow_to_target(x,alpha,d):
    _,pi=material(x)
    rates=edge_rates(x)
    offers=[alpha/2,(1-alpha)/2,alpha/2,(1-alpha)/2]
    resist=[]
    for (i,j),(f,b),w in zip(ENDS,rates,offers):
        assert pi[i]*f==pi[j]*b
        resist.append(1/(w*pi[i]*f))
    db=d[2]+d[3]
    z=(resist[2]*d[2]+resist[3]*db-resist[0]*d[1])/sum(resist)
    flow=[z+d[1],z,z-d[2],z-db]
    assert advance([0]*4,flow)==list(d)
    assert sum(r*f for r,f in zip(resist,flow))==0
    return z


def finite_relax_grid(n,a1,a2,top):
    grid=[1+(top-1)*k/n for k in range(n+1)]
    # For full relaxation at each stop the edge flows are summed exactly as fractions.
    high_boundary_line=F(0)
    work=0.
    p=material(grid[0])[1]
    oldx=grid[0]
    for xs,alpha in ((grid[1:],a1),(list(reversed(grid[:-1])),a2)):
        for x in xs:
            y,new=material(x)
            yold=material(oldx)[0]
            work-=float(p[1]+p[2])*math.log(float(x/oldx))+float(p[2]+p[3])*math.log(float(y/yold))
            d=[j-i for i,j in zip(p,new)]
            assert d[2]+d[3]==0
            high_boundary_line+=flow_to_target(x,alpha,d)
            p,oldx=new,x
    if n==16 and a1==F(1,4) and a2==F(3,4) and top==F(11,10):
        assert F(7,10000)<high_boundary_line<F(71,100000)
    return J*float(high_boundary_line),work


def quasi_density(x,alpha):
    _,pi=material(x)
    q0=pi[1]/(1-B)
    q1=pi[2]/B
    de=[-(1-B)*q0*(1-q0)/x,(1-B)*q0*(1-q0)/x,B*q1*(1-q1)/x,-B*q1*(1-q1)/x]
    return float(flow_to_target(x,alpha,de))*J


def simpson(n,alpha,top):
    dx=(top-1)/n
    return float(dx)/3*sum((1 if k in (0,n) else 4 if k%2 else 2)*quasi_density(1+k*dx,alpha)
                           for k in range(n+1))


def short_protocol(alpha,n,d,s):
    _,pi=material(F(1))
    p=[q+d*k for q,k in zip(pi,(1,-1,1,-1))]
    rates=edge_rates(F(1))
    weights=[s/sum(rate) for rate in rates]
    assert weights[0]+weights[2]<=1 and weights[1]+weights[3]<=1
    offers=[w*(alpha if i in (0,2) else 1-alpha) for i,w in enumerate(weights)]
    line=F(0)
    for k in range(n):
        flow=current(p,rates,offers)
        assert flow[1]==flow[3] and flow[0]==flow[2]
        line+=flow[1]
        p=advance(p,flow)
        assert p==[q+d*(1-s)**(k+1)*j for q,j in zip(pi,(1,-1,1,-1))]
    assert line==-(1-alpha)*d*(1-(1-s)**n)
    return {"line1_net_to_system":str(line),"boundary_heat_over_kT":round(float(line)*J,10),
            "mean_final_population":[str(k) for k in p],"conditional_offers":[str(x) for x in weights]}


def run():
    cfg=read("inputs.json"); old=read(cfg["material_source"])
    assert old["base_material_hot_odds"]==[2,5] and old["shifted_material_hot_odds"]==[1,5]
    a1,a2=map(F,cfg["business_gate_chances"]); top=F(cfg["log_path_x_from_to"][1])
    n=cfg["grid_legs_per_direction"]; L=cfg["ideal_opportunities_per_hold"]
    s=F(cfg["short_sum_of_up_down_per_edge_given_department"])
    d=F(cfg["initial_checkerboard_weight"]); N=cfg["short_ticks"]
    qf,w=finite_relax_grid(n,a1,a2,top)
    q0,q1=[simpson(cfg["quasistatic_quadrature_panels"],a,top) for a in (a1,a2)]
    delta=math.exp(-(L//2)/2304)
    diff=J*float((a2-a1)*d*(1-(1-s)**N))
    return {"round":2066,"quasistatic_outward_boundary_heat_kT_approx":[round(q0,11),round(q1,11)],
            "closed_quasistatic_Q_boundary_kT_approx":round(q0-q1,11),
            "sixteen_out_back_boundary_heat_kT_full_relax":round(qf,11),
            "sixteen_out_back_drive_work_kT_full_relax":round(w,11),
            "sixteen_out_back_business_heat_kT_full_relax":round(-w-qf,11),
            "per_hold_population_TV_upper":float(f"{delta:.8g}"),
            "finite_wait_boundary_heat_error_kT_upper":float(f"{2*n*2*delta*(J+E):.8g}"),
            "short_fixed_H":{str(a):short_protocol(a,N,d,s) for a in (a1,a2)},
            "short_difference_abs_kT":round(diff,11),
            "short_exclusive_per_step_TV_requirement_with_other_errors_zero":float(f"{diff/(4*N*N*(J+E)):.8g}")}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.check:
        assert result==read("results.json")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2066",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])

