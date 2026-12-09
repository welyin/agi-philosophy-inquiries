# 两次微悬臂结果怎样约束同一对有限金球

## 实物留出

把 Smullin 等人保留的 Day 1 表 V 中各固定程长的全样本拟合均值冻结为六个候选。Geraci 等人的后批实验增加了可切换的磁标定。对相同的六个程长，用其表 V 的95%上限留出。旧均值除以新上限依次为 1.226、1.500、1.643、1.909、2.040、1.867。六个具体中心全在各自的新限制之外，零与旧、新两批的上界相容。早期结果原已按上界发表；此比较说明把有界幅度的拟合中心物理化会有可检出的后果。六行使用同批扫描，不能将六个95%当作六次独立置信试验。复算程序可直接从两份作者 TeX 读取表格并核对。[Smullin 表V](https://arxiv.org/pdf/hep-ph/0508204) · [Geraci 表V](https://arxiv.org/pdf/0802.2350)

## 球体形状与有限振幅

输入为普适、线性叠加、准静态、无屏蔽的附加两体势 $-Gm_1m_2\alpha e^{-r/\lambda}/r$。均匀球与外点之间的角积分正比于 $e^{-r/\lambda}\sinh(s/\lambda)/(rs/\lambda)$；在半径 $s$ 上用密度体积元积分得 $f(x)=3(x\cosh x-\sinh x)/x^3$，$x=R/\lambda$。对第二个不相交球再次积分，球心势等于点源势乘 $f(R_s/\lambda)f(R_t/\lambda)$。程序用 $b(x)=e^{-x} f(x)$，把总指数写成两球表面间隔，保留深层与表层质量实际权重。静止附属薄片的恒定力没有源驱动的一阶分量。共振的支架、同源运动的胶、密度不均和新力受屏蔽均可能改变读数。

以竖轴为驱动与测力方向，横向偏置 $l$，竖直距离 $z=z_0+u\cos\theta$，$r^2=z^2+l^2,\ c=z/r,\ s=r/\lambda$。谐波符号沿用第3840轮。对一周期的力乘 $\cos\theta$ 后分部积分，得到以下无量纲核，公因子为 $2uGm_sm_t/z_{\rm ref}^3$，

$$
 N=\Big\langle \sin^2\theta\,(z_{\rm ref}/r)^3(3c^2-1)\Big\rangle ,
$$

$$
 Y=\Big\langle \sin^2\theta\,(z_{\rm ref}/r)^3 f_s f_t e^{-s}
 [c^2(s^2+3s+3)-(1+s)]\Big\rangle .
$$

对每一候选先用同一个近轴刻度 $H_0$ 归一，再换位置 $j$。相对纯牛顿候选的有号残差为

$$
 \delta H_j=H_0\frac{\alpha(Y_j N_0-N_jY_0)}{N_0(N_0+\alpha Y_0)}.
$$

六点全部满足 $N_0>|\alpha|Y_0$，上式关于 $\alpha$ 单调或恒定，表内两端就是参数对称区间的完整像。校准平均的随机误差和状态依赖的支架增益须另计。2008年数据单独在66 µm容许 $|\alpha|\le150$，2020年 Eöt-Wash 两种空间周期对同一普适势给出引力强度 $|\alpha|=1$ 仅在 $\lambda<38.6$ µm 才与限制相容；程序在66 µm仅用保守包络 $|\alpha|\le1$，不从图外推更精确的值。两个装置的置信界各自解释。[独立扭秤实验](https://arxiv.org/pdf/2002.11761)

## 如果荷按中子数登记

对中性物料设 $q_i=(B-L)_i/\mu_i=(A_i-Z_i)/\mu_i$，天然混合物用中子数总量除以总质量。令相互作用强度改成 $\beta q_sq_t$。这额外选定了一种荷、一个程长和线性核，本身提供不了规范群或新粒子。设测试块为纯金，栅格的两个互补区域等几何，且整块均匀源的同步投影为零。则有号调制由 $\rho_{\rm Au}q_{\rm Au}-\rho_{\rm Si}q_{\rm Si}$ 给出，与通用质量模板的比例为

$$
 L=q_{\rm Au}\frac{\rho_{\rm Au}q_{\rm Au}-\rho_{\rm Si}q_{\rm Si}}
                 {\rho_{\rm Au}-\rho_{\rm Si}} .
$$

若两模板在所有拟合位置、相位与几何误差下均成此比例，则金球对上的有效上限是 $\alpha_{AA}^{\max}=\alpha_{\rm tab}q_{\rm Au}^2/L$。这是理想栅的精确结果。原装置有限边缘、附磁层、空洞、覆盖层和重定位会改变组成模板，原表只发表一种质量模板。不能把此标量重标作为实际 B−L 的置信界；要赋予该解释，需按成分重算各场复响应并通过原拟合。一般情况下，即使已知 $\sum_iK_i\rho_i$，也不能推出 $\sum_i K_i\rho_i q_i$。

改成同半径硅球作为源，保留原来的金接收器、源位移和球心路径。新源须独立称量且校准，报告比较同一轴向两种物料，形成 $C=H_{\rm Au}-(m_{\rm Au}/m_{\rm Si})H_{\rm Si}$。普适质量荷给 $C=0$。给定 B−L 以及上述理想栅前提，

$$
 C=H_0\frac{\alpha_{AA}Y_0(1-q_{\rm Si}/q_{\rm Au})}{N_0+\alpha_{AA}Y_0}.
$$

若两次力读数热噪声谱均为 $S$，分配独立总曝光 $t=t_A+t_S$，则 $\mathrm{Var}(C)=S(1/t_A+w^2/t_S)$，其中 $w=m_{\rm Au}/m_{\rm Si}$。最小值 $S(1+w)^2/t$ 对应 $t_S/t_A=w$。忽略此加权会高估更换物料的可行性。加入新物料的密度、纯度、轨迹以及任何不随源质量等比缩放的外部力均需独立标定。[硅同位素数据](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=Si) · [金同位素数据](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=Au) · [硅密度](https://physics.nist.gov/cgi-bin/Star/compos.pl?matno=014)
