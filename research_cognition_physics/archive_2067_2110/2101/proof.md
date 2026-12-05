# 一个后继的衰变能替前一顶点校准哪一部分自旋？

## 三个真实样本及其分母

BESIII 用 $(10087\pm44)\times10^6$ 个 $J/\psi$ 研究 $\Xi^-\bar\Xi^+$。两边均经 $\Xi\to\Lambda\pi,\ \Lambda\to p\pi$ 到六条带电径迹及其电荷共轭；经顶点、飞行长度、质量及四动量拟合等选择后约有 $5.8\times10^5$ 个候选，侧带背景 $2034\pm45$。九角联合似然同时拟合两项产生参数及六项衰变参数。以下使用表I与表III。2022年同一合作组的较小样本属于本测量的历史前身，未作为独立数据累加。[2026年原文第3页及表I、III](https://arxiv.org/pdf/2602.20524) · [2022年原测量](https://doi.org/10.1038/s41586-022-04624-1)

固定靶 E756 另测同种两级衰变。其第一种方法用逐事件混合模拟修正接受度，对正负母粒子**分别**拟合斜率；取约21万负粒子和7万正粒子。其另一种比值方法固定了外部乘积值，不能作为同一件事的又一个独立绝对读数。HyperCP 的**极化束**则来自约 $1.44\times10^8$ 个经过选择的 $\Xi^-$ 衰变；表II按动量分五档给两条不同方向的质子斜率。三个实验的事件来源彼此分开，HyperCP 每行两个数来自同一批径迹。所有数均为指定链上的条件角响应，实际碰撞到合格径迹的效率与无条件分支比仍需另给。[E756 第5—6页](https://lss.fnal.gov/archive/2000/pub/fermilab-pub-00-410-a.pdf) · [HyperCP 式4—9及表II](https://ppd.fnal.gov/experiments/e871/public/publications/ref_papers/xi_beta_04_local.pdf)

## 可以与独立数据直接比的量

记 $\alpha=\alpha_\Xi$、$a=\alpha_\Lambda$。$\mathbf n$ 是 $\Xi$ 静系的 $\Lambda$ 方向，$\mathbf m$ 是 $\Lambda$ 静系的质子方向，两系用相同的静系螺旋轴运输。全角展开、对另一翼包容后，$h=\mathbf n\cdot\mathbf m$ 的密度为 $(1+D h)/2$，$D=a\alpha$。该投影不要求人为制备无极化母粒子，只要角积分不受未校正的选择偏倚。BESIII 粒子侧得到 $\alpha=-0.3813,\ a=0.7434$，反粒子侧是 $0.3873,-0.7478$。未使用 E756 调参。[BESIII 表I、III](https://arxiv.org/pdf/2602.20524) · [E756 原始比较](https://doi.org/10.1103/PhysRevLett.85.4860)

| 指定衰变链 | 由 BESIII 预报 $D$ | 拟合统计标准差（一阶） | E756 独立实测 | 实测减预报 |
|---|---:|---:|---:|---:|
| $\Xi^-$ | −0.283458 | 0.002038 | −0.2963 ± 0.0042 | −0.012842 |
| $\bar\Xi^+$ | −0.289623 | 0.002034 | −0.2894 ± 0.0073 | +0.000223 |

传播统计误差含 $2a\alpha\,\mathrm{Cov}(a,\alpha)$，两侧相关系数分别为 $0.312,0.316$。若将两个参数的系统偏移分别限于各自印刷的一宽，乘积额外变动的绝对值至多 $0.000945,0.001031$；这是矩形预算。粒子侧中央差值得保留。两只探测器、时期及接受度不同；报告不由这个偏差断定新物理，亦不把粒子和反粒子结果合成一个新显著度。[输入与计算](inputs.json) · [结果](results.json)

再检横向作用。采用 HyperCP 的有向轴，$\beta=2\,\mathrm{Im}(S^*P)$、$\gamma=|S|^2-|P|^2$，其中 $|S|^2+|P|^2=1$；$\phi=\arg(\gamma+i\beta)$。在第 $i$ 个径向动量档，HyperCP 的两条方向斜率为 $X_i=(\pi/4)aP_i\beta,\ Y_i=(\pi/4)aP_i\gamma$，$P_i$ 为母粒子极化量值。因此只用 BESIII 的 $\phi_\Xi=-0.0008\pm0.0072\pm0.0010$ rad 和 HyperCP 已测的 $Y_i$ 就有

$$
X_i=Y_i\tan\phi_\Xi .
$$

这个预报消去各档未知极化及 $\Lambda$ 分析本领；允许两横分量同时被一正数衰减。191 GeV/$c$ 档给 $Y=0.02109\pm0.00040_{\rm stat}$，预报 $X=-0.00001687$；独立读出方向给 $-0.00123\pm0.00040_{\rm stat}$。五档逐项列于数表。不能把五次预测视为具有独立的 $\phi$ 误差，且同档原始斜率误差可相关。另用 HyperCP 已自行合并的 $\phi=-2.39^\circ\pm0.64^\circ\pm0.64^\circ$，与 BESIII 差 $0.04091$ rad；各实验的统计、系统按独立高斯尺度合成时是 $2.35$ 个标准差。该比较直接检验测得的转角，未用旧文从历史 $\alpha_\Xi=-0.458$ 推出的 $\beta,\gamma$ 作为另一条独立信息。[HyperCP 表II、III](https://ppd.fnal.gov/experiments/e871/public/publications/ref_papers/xi_beta_04_local.pdf) · [BESIII 表I](https://arxiv.org/pdf/2602.20524)

## 同一条链还能检什么

允许首顶点为相干 $S,P$ 衰变，亦允许未读环境在 $\Lambda$ 飞行中区分沿 $\mathbf n$ 的两条自旋本征线而保持各自人口。在扣去共同进动后，取两种环境状态重叠为 $g\in[0,1]$，记实际收到的横向系数为 $b=g\beta,\ c=g\gamma$。若有额外恒定的相对进动，它还会同时旋转 $(c,b)$，以下半径不变。先按母粒子产生方向事前分箱，取具名法向 $\mathbf e$，平均母极化为 $p\mathbf e$。末端角密度相对于双球均匀测度为

$$
1+\alpha p z+a\,\mathbf m\cdot\big[(\alpha+p z)\mathbf n+
p b(\mathbf e\times\mathbf n)+p c(\mathbf e-z\mathbf n)\big],\qquad z=\mathbf e\cdot\mathbf n .
$$

对真实联合事件记五个矩

$$
U=3\langle z\rangle,\quad D=3\langle h\rangle,\quad
L=9\langle zh\rangle,\quad
B=\tfrac92\langle(\mathbf e\times\mathbf n)\cdot\mathbf m\rangle,\quad
C=\tfrac92\langle(\mathbf e-z\mathbf n)\cdot\mathbf m\rangle .
$$

用球面二阶矩 $\langle n_i n_j\rangle_{\rm unif}=\delta_{ij}/3$ 积分，依次得到 $(\alpha p,\alpha a,ap,ap b,ap c)$。于是只要 $L\ne0$，$\alpha^2=UD/L$，实收横向向量为 $(b,c)=(B,C)/L$。不需要预先知道束极化和第二级的分析本领。单纯相干顶点给一项可以事前检验的等式；实重叠为 $g$ 时给正的定量缺口：

$$
\mathcal R=L^2-LUD-B^2-C^2
          =L^2(1-\alpha^2)(1-g^2).
$$

$p=0$ 或 $a=0$ 时同一公式仍成立，但无法识别横向传递。相反生产半球在固定取向下可抵消极化，故应事前分箱、统一相对取向；不能用目标质子的结果事后挑选极化方向。公式要求排他支的纵向传递规律、角坐标和响应已核，若有纵向翻转等其它操作，应开放更多矩重新检验。从事件估计非线性 $\mathcal R$ 时需协方差或用不重叠子样本估计乘积；不能将同批五个样本均值的乘积称为无偏。[HyperCP 式4—9的纵横投影](https://ppd.fnal.gov/experiments/e871/public/publications/ref_papers/xi_beta_04_local.pdf) · [实体矩阵积分的复算](check.py)

例如取 $1/2\le\cos\theta_\Xi\le1$，定向使 $p>0$。BESIII 的产生参数 $\alpha_\psi=0.5851,\Delta\Phi=1.2205$ rad 给 $p=0.245903$，即用 $1+\alpha_\psi t^2$ 加权积分 $\sqrt{1-\alpha_\psi^2}\sin\Delta\Phi\,t\sqrt{1-t^2}/(1+\alpha_\psi t^2)$，$t=\cos\theta_\Xi$。生产角接受度前本窗占 $0.28060$。在该输入上两套实体模型可有相同 $U,D,L$ 和相同的 $\arctan(B/C)$。共同纵向分母 $L=0.182804$，$g=1$ 或 $1/2$ 时却有 $C=0.168993$ 或 $0.084497$，$\mathcal R=0$ 或 $0.021419$。后者可由沿 $\mathbf n$ 以概率 $1/4$ 施加一次相对 $\pi$ 相位、封存其物质记录来实现。它改变完整横向强度，并非能通过同一完整九角似然的等价描述。表I采用相干振幅关系，未报告把 $g$ 独立放开所得的角矩或拟合区间。[产生和衰变原文](https://arxiv.org/pdf/2602.20524) · [两种模型数值](results.json)

把第一步的 $\mathbf n$ 封存，仍假定能在共同规范的自旋轴上接到一个活的 $\Lambda$。全角平均把任意输入自旋缩放为 $(1+2c)/3$；故给一只最大纠缠测试伙伴时，目标 Bell 态重叠 $F_e=(1+c)/2$。两套模型给 $0.962226$ 和 $0.731113$。即使完整径迹已测齐，也不能把衰变后留下的质子当成还活着的 $\Lambda$；分开的自旋交付和径迹读出须各用实际许可、独立重复。还有一项较弱、带明确操作假设的实测下界：在上述保纵向模型、已核有向轴、$a>0$、同一有向横向系数且 $|aP_i|\le1$ 下，$c\ge4Y_i/\pi$。若191 GeV/$c$ 档的正斜率总绝对误差至多0.002，给 $F_e\ge0.51215$。该0.002是可审查的总预算；表II只印逐档统计误差，表III给合并系统项，不能把这一下界当作实验公布的置信下限。[HyperCP 原始有号分量](https://ppd.fnal.gov/experiments/e871/public/publications/ref_papers/xi_beta_04_local.pdf)

这一连接只用了已制备超子、两次弱衰变和共同留下的动量记录。静质量、束动量、重建响应和实际生产顶点是输入。测得的带电衰变参数涉及弱振幅与强子末态，不能单凭这一支求 CKM 相位；BESIII 两条共轭链对强、弱相位的解释还采用论文注明的同位旋及小相位展开。专题闭环的公共记录与后继作用在这里有一套可反驳的实物对应，但闭环原出生门产生这些超子及其动力学仍是独立问题。[实验对弱强相位的定义，式1—3](https://arxiv.org/pdf/2602.20524) · [本阶段整体条件](../../archive_2001_2033/_shared/whole_physics_after2033.md)
