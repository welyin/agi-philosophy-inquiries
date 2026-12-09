# 从同一条带的带电跃迁到两实光子的粒子—空穴产生

## 对象、量纲和比较试验

以 $\hbar=c=1$ 计。第3509轮的同胞心八轨带在三维第一布里渊区满足

$$
h_B(p)=m\beta+\sum_i B\{\alpha_i\sin(p_i/B)+\eta_i[1-\cos(p_i/B)]\},
\qquad E_B^2=m^2+4B^2\sum_i\sin^2(p_i/2B).
$$

七个矩阵两两反对易，平方均为单位。每一正负带各四重；用总谱权除以二与一份四分量 Dirac 理论比较。三种质量为 $(1,2,3.2)m_e$，$B\ge710000$ MeV。冻结负带填满的真空、自由横向 Maxwell 模、光子能量和通量的独立校准、同一电荷的直键 Peierls 指数和初末态分辨。两束各一光子，$q_1=+w\hat z,\ q_2=-w\hat z$。源定义每束单光子电矢势的盒归一 $(2wV)^{-1/2}$。已有物料输入、探测协议分别见[3509](../../archive_3491_3527/3509/proof.md)、[3680](protocol.md)。在树阶只取这条指数产生的顶点；另加局域规范不变极化率（如正则序 $\psi^\dagger\beta\psi\,|\mathbf E|^2$）会保持零场带谱和一光子树顶点，同时改变此试验。

## 在壳振幅与绝对截面

产生的正带粒子动量为 $p=r n$，负带空穴的物理动量为 $-p$。实物料的等式 $E_B(rn)=w$ 同时确定径向动量与逐事件能量收支。吸收任一光子后，虚传播线的能量参数均为 $-w+w=0$，落在带隙内。记

$$
G_\pm=-h_B(p\pm w\hat z)/E_B^2(p\pm w\hat z),\qquad P_\pm=(1\pm h_B(p)/w)/2.
$$

虚传播线包括电子与空穴的两个谱投影。有向实空间直键沿其键积分；对 $x,y$ 横偏振，入射波在相应直键上取同一相位。因此剥去电荷和光子归一后，一阶横顶点与混合二阶顶点为

$$
V_a=\alpha_a\cos(p_a/B)+\eta_a\sin(p_a/B),\qquad
C_{ab}=\frac{\delta_{ab}}{B}\{-\alpha_a\sin(p_a/B)+\eta_a\cos(p_a/B)\}.
$$

指数二阶展开中的 $1/2$ 由两个不同光子模的混合乘积抵消。同一带的二阶跃迁核、角向强度及未偏振截面为

$$
M_{ab}=V_bG_+V_a+V_aG_-V_b+C_{ab},\qquad
S_{ab}=\tfrac12\|P_+M_{ab}P_-\|_F^2,\qquad S=\tfrac14\sum_{a,b=x,y}S_{ab},
$$

$$
\sigma_B=\frac{\alpha_{\rm em}^2}{4w^2}
  \int d\Omega\,\frac{r^2}{v_r}S(n),\qquad v_r=\frac{\partial E_B(rn)}{\partial r}.
$$

归一可由盒中费米黄金律直接核对。振幅的光子系数为 $e^2/(2wV)$，末态和为 $V\int d^3p/(2\pi)^3$，能量约束给 $1/(2v_r)$；乘 $2\pi$ 后除以相向单光子在盒中的通量 $2/V$ 即得上式。没有对两个指定入射束额外除以二。两种吸收次序和接触项均相干相加。角向平均前的 $S_{ab}$ 具有 $\mathrm{MeV}^{-2}$ 量纲，与总截面是不同读数。

## 全能窗解析下界

下标 0 表示连续 $h_0(p)=m\beta+\sum_i\alpha_i p_i$。设 $w_l=2.5,\ w_h=10.5$ MeV，$m_l=m_e$，$p_0=\sqrt{w^2-m^2}$。第一布里渊区中 $E_B^2-m^2\ge4|p|^2/\pi^2$ 排除远处的另一张壳。小球内径向导数严格为正。从 $\sin x/x\ge1-x^2/6$ 得

$$
 p_0\le r\le gp_0,\quad
 g=\big[1-(\pi w_h/2B)^2/24\big]^{-1},\quad r_*=gw_h,\quad d=w_h(g-1).
$$

每条射线由连续性和径向单调恰交一次。径向速度为 $(r/w)\sum_i n_i^2\operatorname{sinc}(rn_i/B)$，此处 $\operatorname{sinc}x=\sin x/x$，故

$$
1\le\frac{r^2/v_r}{wp_0}\le\gamma=\frac{g}{1-r_*^2/(6B^2)} .
$$

定义 $D(t)=d+t^2/(2B)+t^3/(6B^2)$。对任意共同平移 $s=0,\pm w\hat z$，当 $|rn+s|\le t$ 时，晶格与连续符号 $h_B(rn+s),h_0(p_0n+s)$ 的算符范数差至多 $D(t)$。这是径向差至多 $d$、七个 Clifford 分量的欧氏范数恒等式，以及正弦与余弦余项的直接结果。于是

$$
d_P=\frac{D(r_*)}{2w_l},\qquad d_R=\frac{D(r_*+w_h)}{m_l^2}
$$

分别控制端点投影差和任一虚传播子差。后一式用逆矩阵恒等式及两物料的最小带隙 $m_l$。又有 $\|V_a\|=1,\ \|V_a-\alpha_a\|\le r_*/B,\ \|C_{ab}\|\le1/B$。逐项展开乘积之差给

$$
\|M_{ab}^B-M_{ab}^0\|\le d_M=2[d_R+2r_*/(Bm_l)]+1/B .
$$

在外侧加上端点投影后，上界增至 $d_M+4d_P/m_l$，其中 $\|M^0\|\le2/m_l$。八维矩阵的 Frobenius 范数除以 $\sqrt2$ 至多是算符范数的二倍。对四偏振与球面角取归一平均 $\langle\cdot\rangle$，三角不等式遂给

$$
\left|\sqrt{\langle S_B\rangle}-\sqrt{\langle S_0\rangle}\right|
\le D_A=2(d_M+4d_P/m_l).
$$

对一份连续 Dirac，令 $b=p_0/w,\ s=4w^2$，真空未偏振树截面为

$$
\sigma_0=\frac{2\pi\alpha_{\rm em}^2}{s}
\left[(3-b^4)\log\frac{1+b}{1-b}-2b(2-b^2)\right].
$$

由对数项 $\ge 2b$ 及 $b^2-b^4\ge0$ 得 $\sigma_0\ge\pi\alpha_{\rm em}^2 b/w^2$。代回角积分给 $\sqrt{\langle S_0\rangle}\ge1/w$。截面取用[Breit–Wheeler 原始论文](https://doi.org/10.1103/PhysRev.46.1087)及[Gould–Schréder 反应计算](https://doi.org/10.1103/PhysRev.155.1404)。

结合相空间界，若 $e_*=w_h D_A<1$，则

$$
(1-e_*)^2\le\sigma_B/\sigma_0\le\gamma(1+e_*)^2 .
$$

所有界在最小登记带宽最弱，$D_A\le0.005235\ {\rm MeV}^{-1}$，$e_*\le0.054967$。以未舍入常数计算，再向外取整，得三质量、全连续窗、全部末态方向积分的统一区间 **$[0.89308,1.11296]$**。

## 偏振留出与适用范围

在 $B=710$ GeV、$m=m_e,\ w=3$ MeV、$n=\hat x$，固定顺序 $xx,xy,yx,yy$ 的 $S_{ab}$ 为 $0.02504138,0.22222222,0.22222222,4.9593\times10^{-12}$ $\mathrm{MeV}^{-2}$。连续模型的 $yy$ 为零。该弱通道只表示指定方向上的树阶系数，实际区分需要包含有限角宽、束流和背景。四个能点乘三种质量的直接求积与连续截面均相符到相对 $2\times10^{-9}$；整窗保证来自上述不等式。[主代码](check.py) · [结果](results.json)

光子场的量子化、线性色散、共同速度与通量校准均为本次登记的设备输入。计算只涵盖稀薄束真空树阶。等能反向且固定晶轴的两束在热分布的六维入射动量测度中占零测集。尚需对非零体积的入射分布控制振幅、偏振、介质占据和相空间，才可比较第3676轮的热产生率。
