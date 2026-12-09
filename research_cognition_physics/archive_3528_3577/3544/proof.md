# 一只真实转子能从自旋伙伴关系取得多少角动量

## 装配和可比较的准备

继续使用[上一组星形交换](../3540/proof.md)。探针 $p$ 接触 $a$ 和处于自旋 $j$ 表示的核心 $C$，$b$ 为与 $a$ 同型的另一个伙伴。写 $d=2j+1$，$P_{ab}$ 为交换，令 $G=(1-P_{ab})/2$。增加一只惯量 $I$ 的实际转子，$L=-i\hbar\partial_\theta$，接线规律和交换强度为

$$
U_\theta=e^{-i\theta G},\qquad K_\theta=U_\theta K_0 U_\theta^\dagger,\qquad
K_0=\boldsymbol\sigma_p\cdot\boldsymbol\sigma_a+2\boldsymbol\sigma_p\cdot\mathbf J_C,\qquad H_{\rm int}=\kappa K_\theta .
$$

$\mathbf J_C$ 以 $\hbar$ 为单位。$\theta=\pi$ 交换两伙伴接线。$ab$ 可以准备为单态（$r=1$）或均匀三重态（$r=0$），其余两部分各自完全混合且与 $ab$ 独立。这两种准备与 $U_\theta$ 对易，$p,a,C$ 的约化态相同；故在任一固定角度，对交换能的整个概率分布相同。新增输入为接线规律、惯量及制备。具有相同夹紧能谱的接线是否可通过释放转子区分，是本轮检验对象。

## 精确角动量账和有功口的反射

$[L+\hbar G,K_\theta]=0$，谱反射 $S_\theta=\mathrm{sign}_+(K_\theta)$ 也有此性质。因而 $S_\theta^\dagger L S_\theta-L=\hbar(G-S_\theta^\dagger G S_\theta)$。若 $ab$ 的投影读数从 $r$ 变为 $r'$，角动量从 $m\hbar$ 变为 $(m+r-r')\hbar$。对初始单态，压回单态的振幅在 $pC$ 上是 $D=\mathrm{Tr}_a(S_0)/2$，变换概率为 $T_s=1-\mathrm{Tr}(D^2)/(2d)$。对 $d>1$，先将 $aC$ 耦合成 $j\pm1/2$，在其中自旋 $s$ 子空间上，正、负本征的差为 $(1+2\boldsymbol\sigma_p\cdot\mathbf J_s)/(2s+1)$（$s=0$ 取正）。对 $a$ 求部分迹得

$$
D=\frac{1}{d}+\frac{2(d^2-2)}{d(d^2-1)}\boldsymbol\sigma_p\cdot\mathbf J_C,\qquad
T_s=\frac{2d^2-3}{d^2(d^2-1)} .
$$

$d=1$ 时 $S_0=P_{pa}$，故 $T_s=3/4$。反射幺正且自伴，两个子空间反向通量迹相等，均匀三重态的变换概率为 $T_s/3$。在 $d=1,2,3,5$，$T_s=0.75,0.416667,0.208333,0.078333$。这些是关系敏感而冻结能谱看不见的有号机械冲量。

驱动反射的能量来自工作库。令 $E_R=\hbar^2/(2I)$，能级为 $wE_R$，两端交换关断。在固定 $v=m+r$、$e=m^2+w$ 的块，将自旋空间的 $r$ 分量嵌入转子与工作库的 $m=v-r,\ w=e-(v-r)^2$，在完整块上实行同一 $S_0$，其余取恒等。由嵌入可见总能和角动量均保持。$w=8,m=1$ 时 $0\le w'\le12$ 的有限库足够全部分支。付出的工作与反冲相关，原伙伴随整个幺正演化；单独忽略工作库可损失相干。这一构造登记了可实施该块操作的控制权限。有关能量平移工作库的背景见 [Åberg](https://arxiv.org/abs/1304.1060)。

## 不用驱动反射，直接释放装配

取单一不显含时间的哈密顿量 $H=L^2/(2I)+\kappa K_\theta$。在固定 $v$ 子空间等价于 $H_v=E_R(v-G)^2+\kappa K_0$。$d=1$ 时活跃的总自旋 $1/2$ 二维重数空间中 $K_0$ 的对角元为 $0,-2$，非对角元模为 $\sqrt3$；总自旋 $3/2$ 不翻转。定义 $\Delta_v^2=(2\kappa+E_R(1-2v))^2+12\kappa^2$，初始单态的转移概率为

$$
P_v(t)=\frac{12\kappa^2}{\Delta_v^2}\sin^2\!\left(\frac{\Delta_v t}{2\hbar}\right).
$$

均匀三重态取自身的 $v$ 并乘 $1/3$。两次均取 $m=1,E_R/\kappa=2/3,\kappa t/\hbar=\pi/(2\sqrt3)$，原单态转子确定获得 $\hbar$ 和 $2\kappa$，交换能恰好减少 $2\kappa$。均匀三重态平均失去 $0.286674\hbar$ 和 $0.191116\kappa$。换 $d=2,3$，保持设置，原单态转移率分别为 $0.670998,0.475143$。复算含两个部门的实际动能、交换能及有限库可容范围。[输入](inputs.json) · [代码](check.py) · [结果](results.json)

这些量是装置的暂态可观测预报。在定态对角能量的角导数均为零。角坐标和惯量已给定，此模型只建立关系变化与机械反作用的一种共同实现。[两只转子的独立核查](independent_review.md)
