"""Independent exact rotating-frame tests and limiting error controls for 2846."""

import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
READ = lambda path: json.loads(path.read_text(encoding="utf-8"))


def expm(matrix):
    if np.allclose(matrix.conj().T,-matrix,rtol=0,atol=1e-13):
        eigen,vec=np.linalg.eigh(1j*matrix)
        return (vec*np.exp(-1j*eigen))@vec.conj().T
    eigen,vec=np.linalg.eig(matrix)
    assert np.linalg.cond(vec)<20
    return (vec*np.exp(eigen))@np.linalg.inv(vec)


def oscillator(n, displacement=1.0):
    create=np.diag(np.sqrt(np.arange(1,n)),k=-1)
    return np.real_if_close(expm(displacement*(create-create.T)))


def direct_channel(n, omega_h, loss_h, time_h):
    # All entries in units of the elastic matrix element h. Ordering D,B,S.
    raw=math.exp(.5); z=np.zeros((n,n)); ident=np.eye(n)
    detuning=2*math.sqrt(2)*49/math.sqrt(99)
    bare=raw*oscillator(n)
    ladder=omega_h*np.diag(np.arange(n))
    bright=np.block([[ladder,bare],[bare.T,ladder+(detuning-.5j*loss_h)*ident]])
    b0=np.zeros(2*n); b0[0]=1
    xi=np.linalg.solve(bright,b0)
    angle_rate=np.pi/(2*time_h)
    hrot=np.block([[ladder,-1j*angle_rate*ident,z],
                   [1j*angle_rate*ident,ladder,bare],
                   [z,bare.T,ladder+(detuning-.5j*loss_h)*ident]])
    d0=np.zeros(3*n,dtype=complex); d0[0]=1
    state=expm(-1j*time_h*hrot)@d0
    loss=max(0.,1.-np.linalg.norm(state)**2)
    distance=np.linalg.norm(state-d0)
    vector_bound=(2+np.pi/2)*angle_rate*np.linalg.norm(xi)
    assert distance <= vector_bound+2e-11
    # At the rotation endpoint D refers to -C. Build a flagged, trace-preserving
    # test for one half of an entangled control; an independent bypass tests phase.
    v0=np.r_[d0,0j,0j]; v1=np.r_[state,0j,0j]
    bypass=np.zeros_like(v0); bypass[-2]=1
    flag=np.zeros_like(v0); flag[-1]=1
    ref0=np.array([1.,0.]); ref1=np.array([0.,1.])
    a=np.kron(v1,ref0)/np.sqrt(2)+np.kron(bypass,ref1)/np.sqrt(2)
    ideal=np.kron(v0,ref0)/np.sqrt(2)+np.kron(bypass,ref1)/np.sqrt(2)
    leak=np.kron(flag,ref0)
    diff=np.outer(a,a.conj())+.5*loss*np.outer(leak,leak)-np.outer(ideal,ideal.conj())
    flagged_distance=np.abs(np.linalg.eigvalsh(diff)).sum()/2
    assert flagged_distance <= 2*vector_bound+1e-11
    return {"truncation":n,"sideband_spacing_in_h":omega_h,"loss_rate_in_h":loss_h,
            "time_in_inverse_h":time_h,"computed_inverse_column_h":float(np.linalg.norm(xi)),
            "registered_endpoint_vector_bound":float(vector_bound),"exact_endpoint_vector_error":float(distance),
            "loss_population":float(loss),"dephased_output_and_bypass_partner_trace_distance":float(flagged_distance)}


def physical_inverse(n,omega,h,loss):
    # Remove all excited oscillator entries before solving the 2x2 system;
    # this avoids large relative phase errors in direct real-time evolution.
    ratio=math.exp(.5); unit=np.eye(n); D=oscillator(n)
    delta=2*math.sqrt(2)*49/math.sqrt(99)
    ladder=(omega/h)*np.diag(np.arange(n))
    block=np.block([[ladder,ratio*D],
                    [ratio*D.T,ladder+(delta-0.5j*loss/h)*unit]])
    low=[0,n]; high=[i for i in range(2*n) if i not in low]
    A=block[np.ix_(low,low)]; B=block[np.ix_(low,high)]
    C=block[np.ix_(high,low)]; E=block[np.ix_(high,high)]
    correction=np.linalg.solve(E,C)
    col=np.linalg.solve(A-B@correction,np.array([1.,0.]))
    return {"truncation":n,"h_norm_of_inverse_column":float(np.hypot(np.linalg.norm(col),np.linalg.norm(correction@col))),
            "maximum_excited_component_times_h":float(np.max(abs(correction@col))),
            "elastic_displacement_residual":float(abs(D[0,0]-math.exp(-.5)))}


def spin_holdout(j):
    m=np.arange(-j,j+1)
    up=np.diag(np.sqrt((j-m[:-1])*(j+m[:-1]+1)),k=-1)
    X=(up+up.T)/2; Y=(up-up.T)/(2j); Z=np.diag(m)
    pole=np.zeros(len(m),dtype=complex); pole[-1]=1
    max_err=0.0
    for theta in np.linspace(0,np.pi/2,13):
        state=expm(-1j*theta*Y)@pole
        for op,exp,spread in ((X,np.sin(theta),np.cos(theta)),(Z,np.cos(theta),np.sin(theta))):
            err=abs(np.linalg.norm(op@state/j-exp*state) - abs(spread)/math.sqrt(2*j))
            max_err=max(max_err,err)
    assert max_err<5e-14
    return {"J":j,"maximum_spin_residual":float(max_err)}


def floor_from_c_loss(relative_loss):
    # Lower bound on failure for a terminal C-only absorbing channel.
    lo,hi=0.,1.
    for _ in range(64):
        mid=(lo+hi)/2
        if mid < relative_loss*(1-mid)**1.5/3:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def result():
    old=READ(HERE.parent/"../archive_2824_2842/2841"/"results.json")["threshold_rows"]["complex_scalar"]["6.5"]["1e-06"]
    h=1e-20; G=h*math.exp(.5); hbar=6.582119569e-25
    loss=h*h*old["Mc"]/(16*math.pi)
    old_time=.00145485007061581
    fixed_loss_time=loss*hbar/(G*G)
    rows=[direct_channel(8,21,.012,time) for time in (220,700,2000)]
    rows.append(direct_channel(11,21,.012,700))
    assert rows[1]["exact_endpoint_vector_error"]<rows[0]["exact_endpoint_vector_error"]
    assert abs(rows[1]["loss_population"]-rows[3]["loss_population"])<2e-6
    finite_rows=[physical_inverse(n,.2,h,loss) for n in (8,14,22)]
    assert abs(finite_rows[-2]["h_norm_of_inverse_column"]/finite_rows[-1]["h_norm_of_inverse_column"]-1)<1e-12
    spin=[spin_holdout(j) for j in (.5,2.5,8)]
    return {"material_mass_GeV":old["Mc"],"physical_loss_GeV":loss,
            "physical_h_GeV":h,"bare_maximum_G_GeV":G,
            "physical_resolvent_schur_checks":finite_rows,"finite_rescaled_exact_evolutions":rows,"spin_controller_checks":spin,
            "fixed_time_single_pass_necessary_loss_bound":fixed_loss_time/(old_time+fixed_loss_time),
            "minimum_time_for_point99_terminal_success_s":hbar*math.asin(math.sqrt(.99))/G,
            "terminal_C_only_sink_gamma_over_G_example":.03,
            "terminal_C_only_gate_failure_floor":floor_from_c_loss(.03)}


if __name__=="__main__":
    data=result()
    (HERE/"independent_results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2846 independent: exact oscillator, arbitrary-partner controls, spin clock variances and terminal loss checked")
