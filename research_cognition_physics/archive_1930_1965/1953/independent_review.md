# 第1953轮独审　方向已经公开后，质子能保留超子的哪部分自旋

BESIII测了 $e^+e^-\to\Lambda\bar\Lambda$ 的产生角及衰变方向。用2025年论文规定的 $|\alpha_\Lambda|=0.754$，即使两只后继粒子的所有角记录都一样，原有未知自旋的精确恢复概率仍可从单翼0.246降到零。能区分这两种情形的额外读数是**后继质子的横向极化**。以同一有限角窗取样，两能点的相干单振幅读出分别预报0.1870、0.1435。BESIII已发表的是用于计算这两项的母粒子产生参数；这两个子代极化数值有待独立测量。[BESIII 2025，表I和II](https://arxiv.org/pdf/2506.08072)

## 一　角分布与留下的质子

在母粒子静系中，取 $\mathbf n$ 为质子方向，$\boldsymbol{\sigma}$ 为两维自旋矩阵。归一到已发生的排他 $p\pi^-$ 支，$|S|^2+|P|^2=1$。角方向分辨、末态仅有这一对相干分波时，作用于原自旋的矩阵与方向概率密度算符分别是

$$
K_{\mathbf n}=\frac{S I+P\boldsymbol{\sigma}\cdot\mathbf n}{\sqrt{4\pi}},
\qquad
K_{\mathbf n}^\dagger K_{\mathbf n}
=\frac{I+\alpha\boldsymbol{\sigma}\cdot\mathbf n}{4\pi}.
$$

以 $\alpha=2\operatorname{Re}(SP^*)$、$\beta=2\operatorname{Im}(SP^*)$、$\gamma=|S|^2-|P|^2$ 定义符号。设母态极化为 $\mathbf s$，$s_\parallel=\mathbf s\cdot\mathbf n$，$\mathbf s_\perp=\mathbf s-s_\parallel\mathbf n$。输出沿 $\mathbf n$ 的极化为 $(\alpha+s_\parallel)/(1+\alpha s_\parallel)$，垂直分量为

$$
\mathbf s'_\perp=
\frac{\gamma\mathbf s_\perp+\beta\,\mathbf n\times\mathbf s_\perp}{1+\alpha s_\parallel},
\qquad \beta^2+\gamma^2=1-\alpha^2 .
$$

给每个 $K_{\mathbf n}$ 左乘绕 $\mathbf n$ 的自旋旋转，两个翼的所有方向效应都不变。即使伙伴与超子高度纠缠，其方向联合概率也不能确定 $(\gamma,\beta)$ 在圆上的方位。若附加未读环境在两个本征自旋上分别留下 $e_+,e_-$，角统计仍保持原值，横向长度却会乘上 $g=|\langle e_-|e_+\rangle|$。这个模型可由沿飞行方向随机进动或有自旋记录的后续物质来实现；模型改变的是衰变后接入收件者所见的自旋通道。

Cronin和Overseth实际用碳板火花室测量衰变质子的二次散射，获得1156件可用事例，正文摘要列出 $\alpha=0.62\pm0.07,\ \beta=0.18\pm0.24,\ \gamma=0.78\pm0.06$。正的 $\gamma$ 提供了轨迹之外的自旋读数。这是另一束源和一套需标定分析本领的仪器。其历史 $\alpha$ 与现代输入应分别使用。实体碳分析器的存在也不能充当可把任意输入完整交回的无损门。[Cronin与Overseth，1963](https://doi.org/10.1103/PhysRev.129.1795)

## 二　同两束能量的一项有限角窗预报

对两能点都保留 $1/2\le c=\cos\theta_\Lambda\le3/4$，选法向 $\hat y$ 的符号使第一个窗内母极化为正。子代只取 $|\mathbf n\cdot\hat y|\le b=1/2$。极化仪的两个分析轴随每个质子取 $\mathbf t\parallel\hat y-(\mathbf n\cdot\hat y)\mathbf n$ 及 $\mathbf n\times\mathbf t$。在角接受度已校正、质子自旋搬运与静系定义相配、另一翼包容或正确展开的条件下，后一选择保留前一窗中恰好一半的排他衰变。

以 $\tau=s/(4m_\Lambda^2)$、$\eta=(\tau-R^2)/(\tau+R^2)$。按 $1+\eta c^2$ 事件密度积分后，

$$
\bar P_y=\sqrt{1-\eta^2}\sin\Delta\Phi\,
\frac{\int_{1/2}^{3/4}c\sqrt{1-c^2}\,dc}
{\int_{1/2}^{3/4}(1+\eta c^2)\,dc}.
$$

对质子方向再平均，分析轴上所得二分量为 $\bar P_y(\gamma,\beta)[\arcsin b+b\sqrt{1-b^2}]/(2b)$。在2.3960 GeV取表II的 $R=0.91,\Delta\Phi=42^\circ$，得到 $\bar P_y=0.2976352$，二分量的相干长度0.1870261。2.9000 GeV用 $R=1.04,\Delta\Phi=148^\circ$，相同菜单给0.1435469。在两能点共享同一非零平均横向传递、校准了质子能量和自旋输运依赖时，第二项对第一项的比例为0.7675235。翻到相反的产生半球可独立核符号。表II中 $R$、相位的误差和极化仪的有效率均会传至新读数；这里给的是中央输入的预测。两能点的产生参数都用过原角数据，这个检验新增的是二次质子自旋测量。原表I在2.3960 GeV登记的双标记扣背景计数为596(24)，该分母还未要求任何二次自旋散射。[BESIII，同一数据与角模型](https://arxiv.org/pdf/2506.08072)

## 三　保原伙伴的成功率及可访问资源

若已确知单一 $K_{\mathbf n}$、能保存质子且可随 $\mathbf n$ 做收缩算符，任何宣告成功的精确恢复操作在每个已读方向的每个成功子结果必满足 $T_j K_{\mathbf n}=c_j I$。这是因为保持任意伙伴要求成功信道是恒等信道的一个正倍数，其Choi矩阵秩一。由 $\sum_j T_j^\dagger T_j\le I$ 得 $\sum_j |c_j|^2\le\lambda_{\min}(K_{\mathbf n}^\dagger K_{\mathbf n})=(1-|\alpha|)/(4\pi)$。取一个缩放的 $K_{\mathbf n}^{-1}$ 可达界，逐方向积分即得 $1-|\alpha|$。这里恢复的是自旋及原伙伴，衰变物质与公开记录继续存在。定义中取全角度、理想精确方向和经校准的自旋标架；有限角分辨与粒子截获损失须另行计入。

两翼对任意四维原自旋作同一任务时，给定两个方向的最小特征值相乘，全局允许的联合恢复也受同一乘积限制。2025文中采用CP等模的 $\alpha$，双翼给 $0.246^2=0.060516$。若独立沿用较早 $J/\psi$ 样本实测 $\alpha_-=0.750$、$\alpha_+=-0.758$，结果为0.060500。两者的分母均是已发生指定带电双衰变，再推至全部产生事例还须乘两翼分支比和接受率。[BESIII双侧衰变参数实测](https://arxiv.org/abs/1808.08917)

若每个方向的两本征自旋留下部分可分且不可访问的标记 $0\le g<1$，移除已定旋转后存在两张非零的Kraus矩阵，分别正比于 $K_{\mathbf n}$ 和 $(\boldsymbol{\sigma}\cdot\mathbf n)K_{\mathbf n}$。任何成功的 $T_j$ 若令前者正比非零恒等，即可逆；它无法同时将后者化为标量恒等。因此仅凭质子和方向，对任意旧伙伴的**精确**恢复成功率为零。近似传递仍可连续变好。例如 $g=0.75$ 时，先完成最优幅度校正并消去已知相位，成功分支的Bell重叠为0.875，首个角窗的横向长度变成0.14027。能访问标记并相干擦除、或者从一开始保有未测方向的相干分支，是不同的资源条件。该反例指向可实验检查的物质接口，不修改母粒子角关联的实测结论。

[独立程序](independent_check.py)核对自旋与未知伙伴的振幅、方向积分及两能点数值；[复算结果](independent_results.json)保留原始输入。命令为 `python -B independent_check.py --check`。
