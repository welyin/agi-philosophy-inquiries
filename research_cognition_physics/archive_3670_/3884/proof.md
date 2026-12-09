# 下镜材料对重力态的影响及透射计数的独立检验

## 平直下镜的有限势

取竖直坐标 $z$，在真空半轴 $z>0$ 取势 $Fz$，$F=mg>0$；在镜内 $z<0$ 取常势 $U$。这一步把地球场及材料的相干散射势作为输入。令 $z_0=(\hbar^2/2mF)^{1/3}$，$E_0=Fz_0$，$x=z/z_0$，$\epsilon=E/E_0$，$u=U/E_0$，$\kappa=\sqrt{u-\epsilon}>0$。在上半轴归一化前的波函数为 $\operatorname{Ai}(x-\epsilon)$，在下半轴为 $\operatorname{Ai}(-\epsilon)e^{\kappa x}$。值及一阶导数的连续性给出

$$
\operatorname{Ai}'(-\epsilon)=\kappa\operatorname{Ai}(-\epsilon).
$$

由 Airy 方程，真空半轴上的无量纲未归一化积分为 $\operatorname{Ai}'(-\epsilon)^2+\epsilon\operatorname{Ai}(-\epsilon)^2=u\operatorname{Ai}(-\epsilon)^2$。镜内积分为 $\operatorname{Ai}(-\epsilon)^2/(2\kappa)$。两者相加即得

$$
P_{\rm wall}=\frac{1}{1+2u\kappa},\qquad
\frac{\partial\epsilon}{\partial u}=P_{\rm wall},\qquad
U|\psi(0)|^2=F(1-P_{\rm wall}).
$$

第二式也由能级对势阶高度的微分获得，程序以有限差分核对。第三式中波函数按物理长度归一化，左右的量纲均为力。它给出这个分段势下壁对中子的平均向上接触力，镜所受力反向。若把恒定重力延拓到镜内，平衡方程的重力项也要随之改变。

以 $a_n$ 表示相应的正 Airy 零点参数。大 $u$ 时，$\epsilon_n$ 趋于 $a_n$；将导数式在无穷大处展开并积分，得

$$
\epsilon_n=a_n-u^{-1/2}-\frac{a_n}{6u^{3/2}}+O(u^{-2}).
$$

所有态的首项位移相同，跃迁频率中的这项抵消。若材料另有微弱损耗，取复势 $U-iW$，一阶生存概率衰减率为 $\Gamma_n=2WP_{\rm wall}/\hbar$。临界速度给出 $U=mv_c^2/2$，还需要独立提供 $W$ 才能计算损失。对上板散射、粗糙面、多层镀膜及热沉积去向，这个平底势没有提供参数。[输入与原 Airy 解](inputs.json) · [数值和差分核对](results.json)

## 大缝归一向小缝迁移

固定上侧为镍材料类别，下侧分别装镍和玻璃。只让下镜改变总体效率的假设给出

$$
\widehat R_{\text{玻璃/镍}}(h)
 =\frac{N_{\text{玻璃/镍}}}{N_{\text{镍/镍}}}\,R_{\text{镍/镍}}(h).
$$

用大缝的原论文归一拟合，随后按标称缝高配对小缝原生数据点，采用所有十组匹配。逐点计算 $R-\widehat R$。主指派得到九个正值，平均差 $3.8244$ mHz，均方根差 $4.7753$ mHz。大缝图内标值和正文汇总对两套含玻璃装配的指派不同，改用另一指派仍有九个正值。原图横向误差及共同归一会使点间误差相关，图上误差线的逐点分离只作描述。名义中心吻合也不能代替在实际缝高、入射束和材料表面上逐项匹配。这里检验了既有数据上的预报迁移，没有对未记录的联合误差作显著性推断。[Wautischer 原始研究，图4.9、4.11、4.15及§4.3.5](https://doi.org/10.34726/hss.2015.21336)
