# 第2559轮独审　三向电场反转能否分开反氢重力和杂散极化力

在一个已定位的小体素上，同一物种的三向加速度斜率和一条独立校准的二次Stark谱线，原则上足以消掉未知的静电常量与偶极力。整个云团若只给未配对的光谱与落体数据，这个结论可以精确失败，哪怕两台读头都没有噪声。

## 单个体素的独立标尺

取静电无自由电荷区，$H_{ij}=\partial_i E_j$ 对称且无迹。静态无永久偶极、标量极化率 $\alpha$ 不随偏置变化的指定内态，势能为 $q\Phi-\alpha|E|^2/2$。均匀附加偏置 $\mathbf b$ 不改变 $H$，故同一区域的加速度满足

$$
\mathbf a(\mathbf b)=\mathbf g+K(\mathbf E+\mathbf b),\qquad
K=(qI+\alpha H)/m .
$$

分别切换 $\pm b\mathbf e_j$，每列 $K$ 由加速度中心差取得，$q/m=\operatorname{tr}K/3$。知道三列斜率仍不能把 $\mathbf g$ 与 $K\mathbf E$ 从截距分开。再用不共享加速度拟合的同物种谱线，假定指定跃迁在这一范围有 $\nu(\mathbf b)=\nu_*+s|\mathbf E+\mathbf b|^2$ 且 $s\ne0$；$s$ 是跃迁的差分极化系数，并不需要与力通道的 $\alpha$ 相等。则

$$
E_j=\frac{b(\nu_+-\nu_-)}
{2(\nu_++\nu_- -2\nu_0)},\qquad
\mathbf g=\mathbf a(0)-K\mathbf E .
$$

不需先知道 $s$；若误差能使分母穿零，该分量便无法通过此式验收。谱线简并、张量或线性Stark项、空间不均的偏置、偏置同时改变态选择、磁场或实际采样位置都需要额外标定。运动磁偶极、普通支撑和其他加速度必须在这些式子之外实测。$\mathbf g$ 是该物种给定制备和读头的剩余加速度。

## 同一有限云团的调和场反例

让两个等权、未被空间分辨的源小区位于 $(x,y)=(\pm1,0)$，用归一化长度，$q=0$。两种待排的静电场均是无电荷真空解；以 $\zeta=x+iy$，沿轴取

$$
E_x(x,0)=e(3x-x^3)/2+t h(x^2-1)/2,\qquad t=\pm1 .
$$

把右侧多项式记为 $f_t$，实际势 $\Phi=-\mathrm{Re}\int^\zeta f_t(z)\,dz$ 独立于第三坐标，满足三维Laplace方程。在 $x=s=\pm1$，有 $\mathbf E=s e\,\mathbf e_x$，$H=t s\,\operatorname{diag}(h,-h,0)$。故两种装置有相同的所有局部场边际和梯度边际，然而 $\langle H\mathbf E\rangle=t he\,\mathbf e_x$ 与其乘积均值零不同。

取每个候选的真加速度为 $\mathbf g_t=\mathbf g_*-(\alpha/m)t he\mathbf e_x$。在**任一均匀三轴偏置**下，两种候选的两条Stark线组成同一个集合，两处加速度也分别组成同一个集合：$\mathbf a_s=\mathbf g_*+(\alpha/m)t s\,\operatorname{diag}(h,-h,0)\mathbf b$。两者各自未带位置或联合标签时，甚至整个谱线形状以及加速度分布也完全一样。在归一化标尺下 $g_*=1,\ \alpha/m=0.2,\ e=1,\ h=0.6$，两种真实 $g_x$ 为 $0.88$ 与 $1.12$。

把同处的场与斜率真正配对，正确公式是 $\mathbf g=\langle\mathbf a(0)\rangle-\langle K\mathbf E\rangle$。若只有独立的空间波动上界，则估 $\langle K\rangle\langle\mathbf E\rangle$ 的偏差范数至多为

$$
\sqrt{\langle\|K-\langle K\rangle\|_{\mathrm{op}}^2\rangle
                 \langle|\mathbf E-\langle\mathbf E\rangle|^2\rangle}.
$$

上述两点样品达到此界。可在脉冲前用局域辅助电场测量、或在重复的同址同分布样本上配对拟合。单站光谱位移与落体事件若能真正在同一小区关联，也可分两者。随机失载与空间选择偏差须保留在分母中。[公式和反例复算](independent_check.py) · [数表](independent_results.json)

## 真实反氢目前提供哪项证据

ALPHA-g 在完成反氢堆积后把阱电极控制在共同地电位的 ±10 mV 内。研究组结合已有电荷限，判定该实验的残余电荷效应可忽略。这里的有限云团反例没有使用该阱的电极分布或重建其误差。[原文 Possible complicating effects](https://www.nature.com/articles/s41586-023-06527-1)

ALPHA 的2016实验在一套受困反氢上交替施加随机电加速与空操作，报告电荷幅 $|q/e|<0.71$ ppb（一个标准差口径）。另一次2023年ALPHA-g实验逐渐降低磁束缚，用向上/向下逃逸及模拟的似然分析得向地加速度 $(0.75\pm0.13_{\rm stat+syst}\pm0.16_{\rm sim})g$。两个结果所用物料、过程和系统校准各自独立。用名义质量 $1.67\times10^{-27}\mathrm{kg}$、$g=9.81\,\mathrm{m/s^2}$ 做数量级换算：若电荷恰在前值，约 $144\,\mathrm{V/m}$ 给一份 $g$，约 $18.7\,\mathrm{V/m}$ 给 $0.13g$。这只是电荷一标准差边界值代入的灵敏度换算，不是该磁阱的实测杂散电场或对2023年结果的重新修正。两篇论文未联合交付这里要求的同址Stark—加速度协方差。[反氢电中性原实验](https://www.nature.com/articles/nature16491) · [ALPHA-g原实验](https://www.nature.com/articles/s41586-023-06527-1) · [本轮主模型](proof.md)
