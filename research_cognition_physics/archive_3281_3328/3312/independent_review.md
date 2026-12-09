# 第3312轮独审｜三粒子末态的守恒应力、迹与自旋二阈值

同一 $\psi,\psi^*,\sigma$ 末态能检查两个不同的源。单位范数自旋二偏振的谱密度从超阈能量 $\epsilon^4$ 起步，最小耦合原始迹的谱密度从 $\epsilon^2$ 起步。只给带荷物料加入指定改善项，系数取 $\xi=2/3$ 时，原始迹的首项消失，余下迹谱与单偏振自旋二谱之比趋于 **39**。以下均为同一弱耦合树图的预报。[输入](independent_inputs.json) · [四维矩阵与积分程序](independent_check.py) · [数表](independent_results.json)

## 接触项的有号检验

取 $\eta=\mathrm{diag}(1,-1,-1,-1)$，$\mathcal L_{\rm int}=+h\sigma X,\ X=\psi^\dagger\psi,\ h=2m^2/v$。三粒子出动量为 $p_1,p_2,p_3$，第三粒为中性，$q=\sum_a p_a,\ r_a=q-p_a,\ D_a=r_a^2-m_a^2$。在 $\langle p_1p_2p_3|T^{\mu\nu}(0)|0\rangle$ 的所用末态相位下，对两场导数的矩阵元带 $i^2=-1$，内部传播子与三点插入的乘积为 $-h/D_a$。三个外腿发射项与张量自身的势能项合成

$$
{\cal M}^{\mu\nu}=h\left[\sum_a
\frac{p_a^\mu r_a^\nu+p_a^\nu r_a^\mu-\eta^{\mu\nu}(p_a\cdot r_a+m_a^2)}{D_a}
-\eta^{\mu\nu}\right].
$$

用 $p_a^2=m_a^2$，分子的散度恰为 $D_a p_a^\nu$。所以三项相加给 $hq^\nu$，必须由 $-h\eta^{\mu\nu}$ 的散度抵消。删去接触项仍可给正确的无迹投影，却破坏全张量守恒并改变迹；单独反转其符号会使剩余散度加倍。脚本对具有三维速度的非质心坐标系直接核对全部分量、洛伦兹变换及三种改善系数。在质心系 $e_{ij}{\cal M}^{ij}=-2h\sum_a e_{ij}p_a^ip_a^j/D_a$。主稿对这一振幅选相反的整体相位，所有谱权相同。[由度规变分生成标量与重力顶角的原始研究](https://doi.org/10.1103/PhysRevD.110.046026)

当三种质量均为 $m$，记 $s=q^2,\ A=\sum_a D_a^{-1},\ A_c=D_1^{-1}+D_2^{-1}$。改善项 $\xi(\eta_{\mu\nu}\Box-\partial_\mu\partial_\nu)X$ 的三体插入用 $\langle3|X|0\rangle=-hA_c$。因此原始洛伦兹迹为

$$
\mathcal T_\xi/h=-1-(s+2m^2)A+3s\xi A_c .
$$

改善项的张量为 $\xi(q^\mu q^\nu-\eta^{\mu\nu}s)\langle3|X|0\rangle$，在质心系纯空间等向，其单位无迹偏振投影为零。阈值 $s=9m^2$ 时 $D_a=3m^2$，给 $\mathcal T_\xi/h=-12+18\xi$。系数 $2/3$ 对应这里**只改善 $X$ 且不改善 $\sigma^2$**，也未添加独立曲率耦合。它是此末态阈值的相消条件。[Callan、Coleman 与 Jackiw 的应力改善](https://doi.org/10.1016/0003-4916(70)90394-5)

## 两种源照到同一末态

取 $\epsilon=\sqrt s-3m>0$，用可辨识末态的 $\rho=(2\pi)^{-1}\int d\Phi_3|\mathcal M|^2$。定义 $\boldsymbol x=(\boldsymbol p_1-\boldsymbol p_2)/\sqrt2,\ \boldsymbol y=(\boldsymbol p_1+\boldsymbol p_2-2\boldsymbol p_3)/\sqrt6$。在质心系，近阈值相空间均布在六维球面 $x^2+y^2=2m\epsilon$。消去总动量后的变量雅可比为 $1/(3\sqrt3)$，得到 $\Phi_3/\epsilon^2\to1/(192\sqrt3\pi^2)$。

对一固定 $e_{ij}$，$e:e=1,\ \mathrm{tr}\,e=0$，球面上的 $\langle[e:(xx+yy)]^2\rangle=(2m\epsilon)^2/12$。从而

$$
\rho_{2,e}\sim\frac{h^2\epsilon^4}{2592\sqrt3\pi^3m^2},\qquad
\rho_{\mathrm{trace},0}\sim\frac{3h^2\epsilon^2}{8\sqrt3\pi^3}.
$$

当 $\xi=2/3$，令 $Y=y^2/(x^2+y^2)$。直接展开三个分母得到 $\mathcal T_{2/3}/h=(16/3-8Y)\epsilon/m+O(\epsilon^2/m^2)$。$Y$ 有 Beta$(3/2,3/2)$ 分布，其期望为 $1/2$，方差为 $1/16$。故领先平方系数为 $52/9$，$\rho_{\mathrm{trace},2/3}\sim13h^2\epsilon^4/(864\sqrt3\pi^3m^2)$。**39** 对应未经 $1/\sqrt3$ 归一化的洛伦兹迹与一个单位自旋二偏振；若选归一化空间标量偏振 $\delta_{ij}/\sqrt3$，相同极限为 **13**。定时空样的 $q$ 能产生此末态，质心系自旋二表示有五个分量，不能将其解释为真空实在壳、无质量引力子的衰变。

独立数值积分将末态拆为中性粒子与不变质量 $2m+v_p\epsilon$ 的带荷粒子对。先以两个二体洛伦兹相空间因子及 $d m_{12}^2/(2\pi)$ 积分，再对对内极角积分；旋转平均通过空间无迹张量的范数平方除以5处理。取 $m=1,\lambda=.001$，在 $\epsilon=.0005,.01,.1,.6$，所得改善迹谱与一偏振张量谱之比分别为 **38.9903、38.8069、37.2252、31.7045**。在 $\epsilon=.0005$，同取对内极角余弦0，$v_p=0.1,0.8$ 的有号改善迹乘 $m/(h\epsilon)$ 为 **−1.86661、+3.73231**。这两个末态可用粒子能量区分。绝对值平方不保留符号；检验相对符号需要与相位已知的参考振幅作干涉。

带荷粒子、反粒子和中性粒子三者可辨，不除 $3!$ 或 $2!$。若改用 $\psi=(Y_1+iY_2)/\sqrt2$，有 $Y_1Y_1\sigma,\ Y_2Y_2\sigma$ 两个正交末态，各有同粒子 $1/2!$，合计与复场计数相同。主参数有 $M=m<2m$，零温真空中中性单粒稳定于带荷对阈值以下。此处只计算所标记三体道的领头谱；其他末态、散射修正、质量与复合应力的重整化会进入完整谱。有限改进系数需要独立几何耦合标定。[三场物料](../3308/proof.md) · [第3311轮改善与静态读口](../3311/transfer_review.md)
