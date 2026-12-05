# 第2793轮　两种实物能隙在指定紧支 Dirac 探针中的绝对谱重

## 固定场、时钟和探针

沿用第1232轮正质量自由 Dirac 场、Minkowski 真空和右楔，选一味场的数算符。采用第2791轮的同一质量与计量单位：原场坐标中 $m=c=\hbar=1$，$x_{\rm old}=x_{\rm phys}$、$t_{\rm old}=4t_{\rm phys}$；故 $\kappa_{\rm old}=\kappa/4,\ E_{\rm old}=E/4,\ T_{\rm old}=4T$。下文 $k$ 是无量纲 boost 频率，末段的 $E,T,\kappa$ 均取第2790轮的物理钟单位。该轮两隙为 $2,3.2$，三档 $\kappa=2\pi(2/3,1,3/2)/\beta_*$，$\beta_*=\log2/2$，因而 $12<\kappa<28$。加速中心在旧图的初始位置 $z_c=1/\kappa_{\rm old}=4/\kappa$。[正谱定理](../2792/proof.md) · [单位与原物料](../2791/proof.md) · [两货与三档加速度](../2790/inputs.json)

固定 $I_n=\int_{-1}^1(1-u^2)^n\,du=2\prod_{j=1}^{n}2j/(2j+1)$，
$$
 b_w(u)=\frac{(1-(u/w)^2)_+^{10}}{\sqrt{wI_{20}}},\qquad
 f(x)=b_{1/4}(x_1)b_{1/4}(x_2)b_w(z-z_c)\chi,\qquad w=1/(4\kappa_{\rm old}).
$$
取标准 Dirac 基中的 $\chi=(1,0,1,0)^{\mathsf T}/\sqrt2$，$\alpha_z\chi=\chi$。每档探针这一形状和位置预先登记，$f$ 紧支于楔内、归一、$C^9$ 且属于原 $H^8$ 范围。选十次多项式的包是新形状标定；不能把以下数值转给任意旧包。三档纵向支撑都在 $1/10<z<5/12$，且 $w>1/28$。实包与所选自旋使居中探针 $B_f=n_f-1/2$ 的范数为 $1/2$，谱测度总质量为 $1/4$。[原偶 CAR 与开关](../../archive_1219_1233/1232/proof.md)

## 将物理单粒子态变到可算的快度谱

各坐标的空间傅里叶变换用 $(2\pi)^{-1/2}$ 归一。固定横动量 $t=(p_1,p_2)$，令 $b=\sqrt{1+|t|^2}$、$p_z=b\sinh y$、$E_p=b\cosh y$。记 $P_\sigma(p)=(1+\sigma H_D(p)/E_p)/2$，$\sigma=\pm1$ 为等时 Dirac 能量符号，物理反粒子扇区取相应共轭。自旋 boost 矩阵 $S(s)=e^{s\alpha_z/2}$。在沿纵向共运的自旋基，等时数据的等距表示为
$$
 h_\sigma(t,y)=\frac{E_p}{\sqrt b}\, S(-\sigma y)P_\sigma(p)\widehat f(p).
$$
核对归一：$P_\sigma(p)= (b/E_p) S(\sigma y)P_\sigma(t,0)S(\sigma y)$，来自 $\alpha_z$ 与横向 Dirac 哈密顿量反对易。在 $P_\sigma(t,0)$ 上有 $P_\sigma\alpha_zP_\sigma=0$，故上式所给 $|h_\sigma|^2dy\,d^2t$ 正好是原 $|P_\sigma(p)\hat f(p)|^2d^3p$。在此基中 boost 参数给 $y$ 的符号平移；频率符号随正负支、内积及反粒子约定可能反射。下界对两种符号一同成立。

写 $\zeta(z)=b_w(z-z_c)$。所选自旋简化为
$$
 h_\sigma(t,y)=\sqrt b\,P_\sigma(t,0)\chi\, e^{\sigma y/2}
 \widehat b_{1/4}(t_1)\widehat b_{1/4}(t_2)\widehat\zeta(b\sinh y),\qquad
 |P_\sigma(t,0)\chi|^2=1/2 .
$$
无量纲 boost 密度 $d_\sigma(k)$ 是 $h_\sigma$ 对 $y$ 作酉傅里叶后，在 $t$ 上的范数平方。把 $d_\sigma$ 积遍实轴给各自的 $1/2$。对真正的两粒子激发 $B_f\Omega$，第2792轮给两带荷谱密度的卷积，所以本轮只需在一段给定频率获得可核的单粒子正下界。

## 在三个中心均成立的解析下界

在横动量方格 $|t_1|,|t_2|\le1$ 内，$1\le b\le\sqrt3<7/4$。记
$$
 J_\sigma(k,b)=\int_{\mathbb R}dy\,e^{-iky+\sigma y/2}\widehat\zeta(b\sinh y).
$$
将积分线移到 $y=u-i\pi/2$ 后
$$
 J_\sigma=\frac{e^{-\pi k/2-i\sigma\pi/4}}{\sqrt{2\pi}}
 \int dz\,\zeta(z)\int_{\mathbb R}du\,e^{-iku+\sigma u/2-bz\cosh u}.
$$
这里 $\zeta$ 支撑在严格正的 $z$ 内。其傅里叶变换为整函数，在 $\operatorname{Im}p\le0$ 可将十阶弱导数分部积分，得 $|\widehat\zeta(p)|\le C(1+|p|)^{-10}$（另可保留支撑左端的指数因子）。在所移条带，沿两侧竖线 $|\sinh(\pm Y+iu)|\ge\sinh Y$，故两侧积分随 $Y\to\infty$ 消失。新积分线上指数衰减允许交换两项积分。这一步使用的是真实紧支模式，而非指定一个频谱曲线。

对 $|k|\le1/4$，内积分实部在 $|u|\le6$ 上非负。仅取 $|u|\le1$，将正负 $u$ 配对后用 $\cosh(u/2)\ge1$，得下界 $2\cos(1/4)\exp[-(7/4)(5/12)\cosh1]$。两端被舍去的潜在负贡献合计不大于
$$
 2\int_6^\infty e^{u/2-e^u/20}\,du
 \le 40e^{-3-e^6/20}.
$$
这里用了 $bz>1/10,\ \cosh u\ge e^u/2$，再换元 $r=e^u$。核心减去两尾严格大于 $1/2$。这两个常数是保守的不等式，例如 $\cos(1/4)>0.96,\ \cosh1<1.55,\ e^6>400$ 已足以验算。

令 $A_s=\int b_s\,du=\sqrt{s}\, I_{10}/\sqrt{I_{20}}$，$R_0=I_{10}^2/I_{20}$。每个横向因子在方格内满足 $|\widehat b_{1/4}(t_i)|\ge(3/10)A_{1/4}$，由支撑内余弦为正得出。纵向有 $|J_\sigma|\ge A_w/10$，用 $e^{-\pi/8}>3/5$ 及 $\sqrt{2\pi}<3$。在上述方格积分，计入酉快度傅里叶的 $1/(2\pi)>1/7$、面积4和自旋投影后得
$$
 d_\sigma(k)\ \ge d_0=
 \frac{2}{7}\left(\frac{3}{10}\right)^4\left(\frac1{10}\right)^2
 \left(\frac14\right)^2\frac{R_0^3}{28},\qquad |k|\le1/4 .
$$
两带荷因子的这两段相互重叠的长度至少是 $1/2-|x|$。对每个物理能隙 $E=2,3.2$ 和 $T\ge1$，核心内 $|\nu|\le3.2+1$，从而 $|\nu/\kappa|\le7/20$，重叠长度至少为 $3/20$。物理钟谱密度为无量纲卷积密度除以 $\kappa$，故
$$
 m_E(T)=\mu_\kappa([E-1/T,E+1/T])\ \ge\ K/T,\qquad K=3d_0^2/280 .
$$
正负频带都可使用此界。$K$ 仅由上面给出的有理常数组成，数表用有理数精确保存；浮点积分只复核移线后的一组截面。该保证没有假定 $d_\sigma(E)>0$ 或某未知核心质量系数。

## 从谱质量到实际可比较的两种翻转概率

沿用原三角开关 $\chi_T=(1-|\tau|/T)_+$。在核心区 $|\widehat\chi_T(E-\nu)|^2\ge c_{\rm tap}T^2$，$c_{\rm tap}=(23/24)^4$。原场的顺、逆二阶响应在第1232轮的 KMS 与频带约定下可共同使用 $A=c_{\rm tap}KT$ 的下界。$m_E$ 是概率谱质量，$A$ 是开关积分的响应下界，带耦合后的翻转概率才从 $\lambda^2 A$ 算起。若要求控制整个开关的热比，以物理钟为准预先取 $r=0.04,\ T=10^{10},\ |\lambda|=10^{-30},\ \epsilon_{\rm op}=10^{-72}$。$1/T\le r<E$。令
$$
 u=\frac{16}{r^4T^2 A},\quad
 s=|\lambda|T/2,\quad R_3\le e^s s^3/6,\quad
 \rho=\frac{2sR_3+R_3^2+\epsilon_{\rm op}}{\lambda^2A}.
$$
这里使用 $\|B_f\|=1/2$ 和每次作用翻转探针的奇数阶余项，$\epsilon_{\rm op}$ 是每个观测概率、对含来源与控制仪器的完整发次的**外加误差合同**。第1232轮的频带尾界和 Dyson 界给
$$
 P_\pm^{\rm obs}\ge (1-\rho)\lambda^2 A,\quad
 \left|\log\frac{P_-^{\rm obs}}{P_+^{\rm obs}}-\frac{2\pi E}{\kappa}\right|
 \le \frac{2\pi r}{\kappa}+\log(1+u)+\log\frac{1+\rho}{1-\rho}.
$$
数表用三档最坏情形验证右侧小于 $\log(1.05)$。这是一份明确的联合充分合同。第2790轮原有的 $10^{-4}$ 单项读出误差并不符合这里的概率误差合同；现有库存也没有这些次数、控制和时长的交付证书。本例未优化界或实验参数。

若全程由第2790轮的定向零质量排流以恒定固有加速度推进，单向整个开窗所需 $\log(M_i/M_f)=2\kappa T$，三档约为 $2.42\times10^{11},3.63\times10^{11},5.44\times10^{11}$。停车、返回、补给及其它推进方式须另算。有效场数学上可选的有限窗口，与同一原有限装置实际可达到的窗口，分别登记。[有限全概率源定理](../../archive_1219_1233/1232/proof.md) · [输入](inputs.json) · [复算与绝对下界](results.json)
