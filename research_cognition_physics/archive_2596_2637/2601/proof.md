# 由内禀长度图样的作功预报静态弱场

## 完整源和力学读数

在三维半径 $a$ 的球内取 $f=P_*a^2[1-r^2/a^2]_+^5$。令 $\tau_{ij}=\epsilon_{ikz}\epsilon_{jlz}\partial_k\partial_l f$。它对称、无散度、在自由表面零牵引，且 $\operatorname{tr}\tau=\Delta_\perp f$。两种制备分别取 $T^{ij}=\pm\tau_{ij}$。采用同一正定各向同性弹性张量 $C$，在零位移下设定本征应变 $\epsilon^*=\pm C^{-1}:\tau$，则工程应力 $\sigma=C:(\epsilon-\epsilon^*)=-T^{ij}$，两种制备的弹性能逐点相同。其余物质、基底、控制和准备资源的静态 $T^{00}$ 须另行匹配；线性弹性近似及其误差属于来源登记。任一相容位移 $v$ 给 $\int\sigma:\operatorname{sym}\nabla v=0$，由平衡及零表面力直接得出。这类夹具无法读出隐藏应力。

实际控制使每个小单元的自然应变加上 $\lambda w(\mathbf y)I$。固定实际应变时，储能导数 $W'_w=\int T^{ii}w\,d^3y$。两次制备有相同模量及图样，有限幅度下相同的二次作功 $9K\lambda^2\int w^2/2$ 在作功差中精确抵消。若允许线性弹性平衡松弛，一阶的相容位移项亦为零。非仿射调制所需的物理能力应付费给定；三维相容性要求 $\operatorname{inc}(wI)=I\Delta w-\operatorname{Hess}w=0$，对非仿射调和函数一般不成立。

## 独立的几何读数

取 $g_{00}=-(1+2\Phi/c^2)$，并定义 $\mathcal E_{ZZ}=c^2R_{0Z0Z}=\partial_Z^2\Phi$，沿 $Z$ 的相对加速度为 $-\mathcal E_{ZZ}\xi^Z$。静态弱场采用

$$
\Phi(\mathbf X)=-\frac G{c^2}\int\frac{T^{00}(\mathbf y)+T^{ii}(\mathbf y)}{|\mathbf X-\mathbf y|}\,d^3y.
$$

这里是对已经条件重建的引力方程作弱场应用。两源的 $T^{00}$ 逐点匹配。设 $k_{\mathbf X}=\partial_Z^2|\mathbf X-\mathbf y|^{-1}$，先于作功数据选取无量纲的 $w=a^3 k_{\mathbf X}$。代入即得

$$
\Delta\mathcal E_{ZZ}= -\frac{G}{c^2 a^3}\,\Delta W'_{w}.
$$

若两源的静态能量密度存在差异，潮汐偏差上界为 $(G/c^2)\|k_{\mathbf X}\|_\infty\int|\Delta T^{00}|$，外部距离 $R>a$ 时可用 $\|k_{\mathbf X}\|_\infty\le 2/(R-a)^3$。作功图样的校准若满足 $\|\delta w\|_\infty\le\varepsilon$，则由弹性能的体积项 $(\operatorname{tr}\sigma)^2/(18K)$ 和 Cauchy–Schwarz，差分作功导数误差至多 $2\varepsilon\sqrt{18KVE_{\rm el}}$。这两项和实际读出不确定性应分别传播。

## 可留出的预报

壳层积分给 $F_0=\int f=2\pi B(3/2,6)P_*a^5$。轴上导数可直接从 $F_0/R$ 取出。对上述双旋源，两种制备的轴向潮汐差为 $48G F_0/(c^2R^5)$。作功图样 $w_2=1+(3z^2-r^2)/(2a^2)$ 经分部积分给 $\Delta W'_{w_2}=-4F_0/a^2$。将源势替换成 $a\partial_zf$，同一探测值归零，而潮汐变为 $-240G a F_0/(c^2R^6)$。此时 $w_3=1+(5z^3-3zr^2)/(2a^3)$ 给 $\Delta W'_{w_3}=12F_0/a^2$。两种图样在物料内非负。改用 $\tau_{ij}=(\delta_{ij}\Delta-\partial_i\partial_j)f$ 时，内部仍有应力，但外部静态潮汐差全为零，因为调和核与 $\Delta f$ 的配对为零。计算用两种求积阶数，比较弹性能差、直接应力积分及解析预报。独审以支杆内实际可改变的储能检验了等总能与等局部能之间的差别。

[第2531轮的前置构造](../../archive_2526_2560/2531/proof.md) · [应力与完整静态源的物理背景](https://arxiv.org/abs/gr-qc/0505040) · [程序](check.py)
