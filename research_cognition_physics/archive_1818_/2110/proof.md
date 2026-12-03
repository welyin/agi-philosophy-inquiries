# 单支筛选给同一双原子联合态留下多少自由

## 被问的两个量

目标电子对为 $|\Phi_+\rangle=(|\uparrow\uparrow\rangle+|\downarrow\downarrow\rangle)/\sqrt2$，其投影记作 $P$。运动 Bell 目标 $|\Psi_+\rangle$ 的投影为 $Q$。同一制备的全体态 $\rho$ 可以混合，也可与外界关联。实验给出电子边缘 $s=\operatorname{Tr}\rho(P\otimes I)=0.855(7)$ 和得到两端均向上后运动测试的条件通过率 $f=0.76(1)$。待判的整对联合保真度是 $t=\operatorname{Tr}\rho(P\otimes Q)$。本文把正文报告值当作测量合同下两项估计，区分数学锐界、仪器偏差与估计量的统计误差。数字取自正文，无图像读取。[Shaw 等，Science (2025)](https://doi.org/10.1126/science.adn2618)

## 从可访问的分支推联合保真度

将 $\rho$ 纯化；运动外的未知自由度随同保留。按电子 $|\Phi_+\rangle$ 分解，目标分量为 $\sqrt s\,|\Phi_+\rangle|\alpha\rangle$，余项范数为 $\sqrt{1-s}$。在归一化前，把 $\uparrow\uparrow$ 分支乘 $\sqrt2$，其向量可写成
$$
v=\sqrt s\,\alpha+e,\qquad \|e\|\le\sqrt{1-s}.
$$
这是因为 $\sqrt2\langle\uparrow\uparrow|$ 在电子目标的正交补上范数为1。令 $\beta=v/\|v\|$、$\theta=\arccos\sqrt f$。当 $s>1/2$ 时扰动球不含原点。由切线或将 $\sqrt s\,\alpha$ 向 $\beta$ 的直线投影，两个态射线间的夹角至多为 $\delta=\arcsin\sqrt{(1-s)/s}$。对 $Q,I-Q$ 两个投影分别用柯西不等式，可得 $\arccos\|Q\alpha\|$ 与 $\theta$ 相差至多 $\delta$，故
$$
s\cos^2\!\big(\min\{\pi/2,\theta+\delta\}\big)
\ \le\ t\ \le\
s\cos^2\!\big(\max\{0,\theta-\delta\}\big).
$$

**两端都可达。** 在运动目标与其一个正交态张成的实平面，取 $\beta=(\cos\theta,\sin\theta)$，$\alpha=(\cos a,\sin a)$，其中 $a$ 分别取上下式的截断角。取 $e=\langle\beta,\sqrt s\,\alpha\rangle\beta-\sqrt s\,\alpha$。用 $|\Phi_-\rangle e$ 实现这项，其中 $|\Phi_-\rangle=(|\uparrow\uparrow\rangle-|\downarrow\downarrow\rangle)/\sqrt2$；若其范数小于 $\sqrt{1-s}$，剩余范数放进 $|\uparrow\downarrow\rangle$。所得真态有指定的 $s,f$，给出所求端点。端点间采用混合制备时，共同约束 $\Pr(Q,\uparrow\uparrow)=f\,\Pr(\uparrow\uparrow)$ 对混合是线性的，整个区间都能达到。[端点态与全域抽查](check.py)

用两个正文中心值，$t$ 恰可在 $[0.300334,0.848466]$ 内变化。$0.855\times0.76=0.6498$ 只是其中一点。若今后另有实测的向上分支发生率、未幸存支信息或相位敏感的联合读数，区间还可收紧。本文未把理想目标有一半向上当成实际有损样本的观测频率。把所印误差当作一组确定容差时另列保守上下界，不将两个单项误差当作联合置信区间。[结果](results.json) · [独立读法](independent_review.md)

## 选择效应和下一次测量

若幸存率实际依赖运动，可让 $s$ 权重的 $|\Phi_+\rangle$ 全配错运动态，$1-s$ 权重的 $|\Phi_-\rangle$ 全配对运动态。两块的向上概率都为一半，未筛的 $t=0$。若对运动态都幸存，错运动态的相对幸存率取 $(1-s)(1-f)/(sf)=0.053555$，只报的条件通过率仍是 $0.76$。这是允许选择效应时的识别反例，并非对实验设备实际偏差的估计。独审给了在同一初始总体上加读旋转分析基的方法，可直接恢复所关心的联合投影。[独立审查](independent_review.md) · [论文对快成像与幸存条件的说明](https://arxiv.org/html/2311.15580v3)
