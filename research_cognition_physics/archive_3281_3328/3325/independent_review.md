# 用实际成对末态和有限基线复核两次质量插入

直接构造两种带电对的产生振幅，保留 Dirac 出射两粒子的四个自旋组合。所得前向系数在 $e^2y^2/(16\pi^2m^4)$ 单位下为 $0.2444444452$ 和 $0.04444444444$，与主证的 $11/45$、$2/45$ 相合。四份复标量与一份 Dirac 物料给出同一软 $hF^2$ 标定时，前向二标尺系数的比仍为 $8/11$。在有限入射不变量下该比继续变化。[原协议](inputs.json) · [独立代码](independent_check.py) · [结果](independent_results.json)

## 两个实物末态

用 $+---$，$\phi=\sqrt Z(a-v)$，此处用 $y=m/(v\sqrt Z)$ 表示对正则场的 Yukawa 导数。Dirac 物料的质量为 $m+y\phi$，复标量的质量平方为 $(m+y\phi)^2$，规范动能均作最小耦合。因此单 $\phi$ 产生顶角分别有 $y$ 和 $2my$。对 $\gamma(k)+\phi(l)\to p+p'$，$s=2k\cdot l$，$D_1=-2p\cdot k,\ D_2=-2p'\cdot k$。忽略各末态共同相位，树图为

$$
\mathcal A_D=ey\,\bar u(p)\left[
\not\!\epsilon\frac{\not p-\not k+m}{D_1}
+\frac{\not k-\not p'+m}{D_2}\not\!\epsilon\right]v(p'),\qquad
\mathcal A_S=2emy\left[
\frac{(2p-k)\cdot\epsilon}{D_1}-\frac{(2p'-k)\cdot\epsilon}{D_2}\right].
$$

同一带电粒子的两个光子接法都要保留。代码在每个积分点将 $\epsilon$ 换成 $k/k^0$，查验每个 Dirac 自旋振幅及标量振幅都为零。再对两个真实横向线偏振取平均，逐一加上可区分的出射自旋，积分两体相空间。没有全同粒子因子。质心系速率为 $\beta$, $s=4m^2/(1-\beta^2)$，

$$
\sigma(s)=\frac{\beta}{32\pi s}
\int_{-1}^1d\cos\theta\,\overline{|\mathcal A|^2}.
$$

原模型中外 $\phi$ 和 $\gamma$ 无质量，带电中间对有严格阈值。只在所选一圈、无独立四点短程项，且远弧足以作两次减除时，把交叉偶的同偏振前向振幅记作 $\mathcal F(s)$。用 $\operatorname{Im}\mathcal F(s)=s\sigma(s)$ 和左右切口可得

$$
\frac{\mathcal F(s)-\mathcal F(0)}{s^2}
=\frac{2}{\pi}\int_{4m^2}^\infty
\frac{\sigma(s')}{s'^2-s^2}\,ds',\qquad |s|<4m^2 .
$$

原算符 $C\,\partial_\mu\phi\partial_\nu\phi T_\gamma^{\mu\nu}$ 的前向顶角是 $Cs^2$，因为两外 $\phi$ 给 $2l_\mu l_\nu$，光子应力给 $2k^\mu k^\nu$。于是上述零频矩与 $C$ 同归一。在 $e=y=m=1$ 的代码单位，$16\pi^2C$ 的被积量是 $\beta^2(1-\beta^2)\int d\cos\theta\,\overline{|\mathcal A|^2}/8$。有限 $s$ 只需再乘 $[1-(s/(4m^2))^2(1-\beta^2)^2]^{-1}$。这也给出可直接验证的区间 $1\le [\mathcal F(s)-\mathcal F(0)]/(Cs^2)\le [1-(s/(4m^2))^2]^{-1}$。这里的正性限于这个已列明的成对切口。含无质量交换、其它轻阈值或额外未匹配接触的理论需要单独处理。[前向解析性和减除条件](https://arxiv.org/abs/hep-th/0602178)

| $s/(4m^2)$ | Dirac 的归一响应 | 一份复标量的归一响应 | 四标量／一 Dirac 的绝对响应比 |
|---:|---:|---:|---:|
| 0，取极限 | 1 | 1 | 0.727273 |
| 0.50 | 1.104405 | 1.086140 | 0.715245 |
| 0.85 | 1.479416 | 1.345400 | 0.661391 |

第三行是另一项真空散射留出。相同软光系数不能保证在亚阈的所有能量有相同的前向形状。此处 $s$ 对应两束可动的 $\gamma,\phi$，静止球的几何光学读数只用其低能局部系数。

## 有限起止时钟

令 $u_\mu=\partial_\mu\phi$，取 Maxwell 应力 $T^{\mu\nu}=-F^{\mu\rho}F^\nu{}_\rho+\eta^{\mu\nu}F^2/4$。保留局部匹配算符后，光子的二次形式可写为用逆张量 $\eta^{\mu\nu}+[2C/(1-Cu^2)]u^\mu u^\nu$ 收缩两次 $F$，再乘 $-(1-Cu^2)/4$。两条偏振有同一主特征锥。对静态源和沿 $z$ 的光线，一阶折射率改变量为 $C(\partial_z\phi)^2$。该表述依赖选定作用及探针归一，只在导数展开、弱背景与几何光学内使用。

在 $a=v-D/r$ 的球外，取相同冲参 $b$，参考时钟位于固定的 $z=-L,+L$。直接沿未扰光路积分到二阶源强，

$$
\Delta t_L=CZD^2\int_{-L}^L\frac{z^2\,dz}{(b^2+z^2)^3}
=\frac{CZD^2}{b^3}\left[\frac{\theta_L}{4}
-\frac{\sin4\theta_L}{16}\right],\qquad \theta_L=\arctan(L/b).
$$

故 $L=b$ 时恰得无限光路共同延迟的一半。对 $\bar Q=2000,b=256$，Dirac 与四标量的有限传播时差分别为 $5.87282\times10^{-12}$ 与 $4.27114\times10^{-12}$；对 $\bar Q=4000$ 分别为 $1.68681\times10^{-11}$ 与 $1.22677\times10^{-11}$。这里采用第3322轮自洽外场的 $D$，比较相同端点和源，读数以惯性背景钟尺的未扰传播时间为零点。实物时钟若也依赖 $a$，发射、接收、偏振选择和端点响应必须共同匹配或差分扣除。取无限端点后才可按固定端点极限对 $b$ 求导得到 $3\pi CZD^2/(8b^4)$ 的偏折量级。有限 $b$ 的这些小数不包含波包、有限频率、光学元件或其它算符的系统误差。[原球外场](../3322/proof.md)
