"""Offline replay of same-device current/heat holdout and hidden-jump identifiability."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bisect(fun, lo, hi):
    a = fun(lo)
    assert a * fun(hi) <= 0
    for _ in range(80):
        mid = (lo+hi)/2
        if a * fun(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def tunnel(energy, r, t, e, kb):
    z = energy/(kb*t)
    return kb*t/(e*e*r) * (1 if z == 0 else z/math.expm1(z))


def evaluate(rates, mark, e, gap, V):
    a,b,u,v = rates
    af,ab,bf,bb = mark
    assert abs(af+ab-a) < 1e-5 and abs(bf+bb-b) < 1e-5
    assert min(*rates,*mark) > 0
    c = a+b+u+v
    pg = (b+v)/c
    flux = (a*v-b*u)/c
    current = e*(pg*(af-ab)+(1-pg)*(bf-bb))/2
    return dict(I_fA=current*1e15, Qd_aW=gap*flux*1e18,
                Qs_aW=(current*V-gap*flux)*1e18, Pg=pg,
                C=c,K=a*b,L=a*v+b*u,system_hz=pg*a+(1-pg)*b)


def orthodox(ts, td, p):
    e,kb,gap,h,rs,rd,V = p
    mark = [tunnel(x,rs,ts,e,kb) for x in (gap-h,gap+h,-gap-h,-gap+h)]
    rates = (sum(mark[:2]),sum(mark[2:]),tunnel(gap,rd,td,e,kb),tunnel(-gap,rd,td,e,kb))
    return rates,mark,evaluate(rates,mark,e,gap,V)


def calibrate_current(i_fA, bath, conductance, sts, tds, p):
    def ts_at(td):
        return bisect(lambda ts: orthodox(ts,td,p)[2]["I_fA"]-i_fA, *sts)
    def balance(td):
        return orthodox(ts_at(td),td,p)[2]["Qd_aW"]-conductance*(td**5-bath**5)
    td = bisect(balance,*tds)
    ts = ts_at(td)
    result = orthodox(ts,td,p)[2]
    return dict(input_I_fA=i_fA, Ts_mK=ts*1000, Td_mK=td*1000,
                predicted_Qd_aW=result["Qd_aW"], predicted_Qs_aW=result["Qs_aW"])


def reconstruct(c,k,l,a):
    b = k/a
    s = c-a-b
    u = (l-a*s)/(b-a)
    return a,b,u,s-u


def physical_marks(rates,p,ts):
    a,b,_,_ = rates
    e,kb,gap,h,_,_,_ = p
    kl = math.exp((gap-h)/(kb*ts))
    kh = math.exp((gap+h)/(kb*ts))
    af = (kh*a-b)/(kh-kl)
    ab = a-af
    return af,ab,kh*ab,kl*af


def parity_calibration(info, lag, slope):
    c,k,l,lam = (info[x] for x in ("C","K","L","system_hz"))
    fast = (c+math.sqrt(c*c-8*l))/2
    slow = 2*l/fast
    weight = (2*lam-slow)/(fast-slow)
    f = [(1-weight)*math.exp(-slow*lag*i)+weight*math.exp(-fast*lag*i)
         for i in range(4)]
    determinant = f[2]-f[1]**2
    trace = (f[3]-f[2]*f[1])/determinant
    product = trace*f[1]-f[2]
    high = (trace+math.sqrt(trace*trace-4*product))/2
    low = product/high
    h1,h2 = -math.log(high)/lag, -math.log(low)/lag
    c1,l1 = h1+h2,h1*h2/2
    w = (high-f[1])/(high-low)
    rate1 = ((1-w)*h1+w*h2)/2
    k1 = (rate1*c1-l1)/2
    a = 2*k1/(slope+math.sqrt(slope*slope+4*k1))
    recovered = reconstruct(c1,k1,l1,a)
    assert max(abs(x/y-1) for x,y in [(c1,c),(l1,l),(k1,k)]) < 1e-6
    return dict(lag_ns=lag*1e9, signed_occupancy_correlation=f,
                recurrence_determinant=determinant, fast_weight=weight,
                slow_rate_Hz=slow,fast_rate_Hz=fast,
                reconstructed_rates_Hz=recovered)


def next_event(rates, mark, deadline):
    a,b,u,v = rates
    af,ab,bf,bb = mark
    result = {}
    for name, channels in (("low",[af,ab,u]),("high",[bf,bb,v])):
        escape = sum(channels)
        any_jump = -math.expm1(-escape*deadline)
        result[name] = dict(wait_mean_ns=1e9/escape,
                            first_S_forward_backward_D_by_deadline=[any_jump*x/escape for x in channels],
                            none=math.exp(-escape*deadline))
    return result


def multiply_row(row, matrix):
    return [sum(row[i]*matrix[i][j] for i in range(2)) for j in range(2)]


def word_density(rates, waits):
    # Ordered system-jump density, stationary start, time in ns.
    a,b,u,v = [x*1e-9 for x in rates]
    c=a+b+u+v
    row=[(b+v)/c,(a+u)/c]
    d0=[[-(u+a),u],[v,-(v+b)]]
    slow=(c-math.sqrt(c*c-4*(a*b+a*v+b*u)))/2
    fast=c-slow
    for delay in waits:
        ea,eb=math.exp(-slow*delay),math.exp(-fast*delay)
        t=(ea-eb)/(fast-slow)
        diag=(fast*ea-slow*eb)/(fast-slow)
        silent=[[t*d0[i][j]+(diag if i==j else 0) for j in range(2)] for i in range(2)]
        row=multiply_row(row,silent)
        row=[row[1]*b,row[0]*a]
    return sum(row)


def block_bound(td,ts,p,ed):
    e,kb,gap,h,rs,rd,_=p
    def demon(x): return tunnel(x,rd,td,e,kb)
    leave=demon(ed-gap)+demon(ed+gap)
    down=demon(-(ed-gap))
    syst=tunnel(-2*gap-h,rs,ts,e,kb)+tunnel(-2*gap+h,rs,ts,e,kb)
    upper=demon(3*ed-gap)
    chance=(syst+upper)/(syst+upper+down)
    # For outward costs x_m=(2m+1)Ed-J, ratio of successive rates bounded
    # by (1+2Ed/x_1) exp(-2Ed/kT) for m>=1.
    geom=(1+2*ed/(3*ed-gap))*math.exp(-2*ed/(kb*td))
    tail=4*gap*upper/(1-geom)*1e18
    return dict(Td_mK=td*1000, outward_per_s=leave,
                chance_system_or_second_outward_before_first_return=chance,
                all_outer_cut_aW_bound=tail, abs_Qd_aW_bound=2*gap*leave*chance*1e18+tail)


def calculate(d, old):
    ex,diag=d["experiment"],d["diagnostics"]
    src=old["adopted_device_scale"]
    e,kb=old["constants_SI"]["e"],old["constants_SI"]["k_B"]
    gap=kb*src["J_over_kB_K"]
    ed=kb*src["E_d_over_kB_K"]
    V=ex["voltage_microV"]*1e-6
    p=(e,kb,gap,e*V/2,src["R_s_ohm"],src["R_d_ohm"],V)
    g=ex["Sigma_W_m3_K5"]*math.prod(ex["demon_total_copper_dimensions_m"])*1e18
    tb=ex["demon_base_K"]
    args=(tb,g,diag["system_K_bracket"],diag["demon_K_bracket"],p)
    current_hold=calibrate_current(ex["reported_current_fA"],*args)
    nominal_q=ex["estimated_demon_aW"]
    td=(tb**5+nominal_q/g)**0.2
    ts=bisect(lambda x: orthodox(x,td,p)[2]["Qd_aW"]-nominal_q,*diag["system_K_bracket"])
    reverse=orthodox(ts,td,p)[2]["I_fA"]
    offb=[block_bound(t,diag["off_system_temperature_ceiling_K"],p,ed)
          for t in diag["gate_off_temperature_K"]]
    # Over the named range use worst outward rate at the warm endpoint, and
    # minimum unconditional return rate at its cold endpoint.
    lo,hi=diag["gate_off_temperature_K"]
    upward=tunnel(3*ed-gap,p[5],hi,e,kb)
    sysmax=sum(tunnel(x,p[4],diag["off_system_temperature_ceiling_K"],e,kb)
               for x in (-2*gap-p[3],-2*gap+p[3]))
    downmin=tunnel(-(ed-gap),p[5],lo,e,kb)
    upper_frac=(upward+sysmax)/(upward+sysmax+downmin)
    uniform_Q=2*gap*offb[-1]["outward_per_s"]*upper_frac*1e18+offb[-1]["all_outer_cut_aW_bound"]
    Toff=(tb**5+uniform_Q/g)**0.2
    t=diag["old_sector_K"]
    rates,mark,base=orthodox(t,t,p)
    assert abs(base["I_fA"]-old["nonequilibrium"]["current_fA"]) < 1e-8
    assert abs(base["Qd_aW"]-old["nonequilibrium"]["heat_D_aW"]) < 1e-8
    c,k,l=(base[v] for v in ("C","K","L"))
    def alt(scale):
        rr=reconstruct(c,k,l,rates[0]*scale)
        mm=physical_marks(rr,p,t)
        return rr,mm,evaluate(rr,mm,e,gap,V)
    scale=bisect(lambda z:alt(z)[2]["I_fA"]-base["I_fA"],*diag["counter_bracket_scale"])
    rr,mm,alt_info=alt(scale)
    assert alt_info["Qd_aW"] < 0 < base["Qd_aW"]
    words=[[0.1],[1,3],[0.2,1.7,4.1],[6,0.2,3,12,1.7]]
    matches=[(word_density(rates,w),word_density(rr,w)) for w in words]
    assert all(abs(x/y-1)<1e-10 for x,y in matches)
    parity=parity_calibration(base,diag["snapshot_lag_ns"]*1e-9,2*gap/(e*e*p[4]))
    assert max(abs(x/y-1) for x,y in zip(parity["reconstructed_rates_Hz"],rates))<1e-5
    return dict(printed_holdout=dict(current_only_calibration=current_hold,
            discrepancy_predicted_minus_printed_Qd_aW=current_hold["predicted_Qd_aW"]-nominal_q,
            reverse_heat_calibration=dict(input_Qd_aW=nominal_q, inferred_Ts_mK=ts*1000,
            inferred_Td_mK=td*1000, predicted_I_fA=reverse),
            current_sensitivity_not_errorbars=[calibrate_current(i,*args) for i in diag["current_sensitivity_fA"]],
            printed_central_first_law_residual_aW=ex["estimated_system_aW"]+nominal_q-ex["reported_current_fA"]*V*1e3,
            printed_signed_D_net_down_per_second=nominal_q*1e-18/gap),
        passive_gate_control=dict(bounds=offb, uniform_55_to_60mK_abs_Qd_aW=uniform_Q,
                                  upper_steady_Td_mK_if_already_in_range=Toff*1000),
        trajectory=dict(anchor=dict(rates_a_b_u_v_Hz=rates,info=base),
                        counter=dict(scale_a=scale,rates_a_b_u_v_Hz=rr,info=alt_info,
                        under_ldb_D_T_mK=1000*gap/(kb*math.log(rr[3]/rr[2])),
                        symmetric_energy_filter_factors=[mm[0]/mark[0],mm[1]/mark[1]]),
                        test_ordered_density_in_ns=matches,three_lag=parity,
                        deadline_ns=diag["prepared_deadline_ns"],
                        anchor_next=next_event(rates,mark,diag["prepared_deadline_ns"]*1e-9),
                        counter_next=next_event(rr,mm,diag["prepared_deadline_ns"]*1e-9)))


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [clean(i) for i in x]
    return float(format(x,".11g")) if isinstance(x,float) else x


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    d=json.loads((HERE/"inputs.json").read_bytes())
    result=clean(calculate(d,json.loads((HERE/d["history"]).read_bytes())))
    content=(json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if ap.parse_args().check:
        if path.read_bytes()!=content:
            raise SystemExit("2303 result differs")
    else:
        path.write_bytes(content)
    print("2303",hashlib.sha256(content).hexdigest()[:12])


if __name__=="__main__":
    main()

