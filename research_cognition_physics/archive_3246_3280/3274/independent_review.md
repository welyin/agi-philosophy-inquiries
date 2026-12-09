# 氘原子发出的两颗光子，哪两个偏振片会同时透光

两颗光子分享一次跃迁的能量，终态的偏振仍能识别源的内部对称性。将两只紫外探头放在亚稳氘原子束两侧，转动一端的线偏振片。用仪器单独测过的透射率与镜头张角，氢样原子 $2s\to1s$ 双电偶极振幅预报相对开放双臂的符合差为 **$+0.2715\pm0.0081$**。Perrie 对这套装置的论文报告差值的绝对值为 **$0.267\pm0.010$**，平行和正交两组计数确定了正号。氘原子计数没有参与上述预报。[发表论文](https://doi.org/10.1103/PhysRevLett.54.1790) · [作者学位论文，第82页](https://dspace.stir.ac.uk/bitstream/1893/32373/1/Perrie-thesis.pdf#page=92)

## 从原子跃迁到偏振片

在非相对论电偶极近似下，两次电偶极作用间的库仑传播在轨道空间有旋转对称性。$s\to s$ 两端的轨道角动量都是零，$T_{ij}\propto\delta_{ij}$。两种时间顺序和完整虚中间态共同给出一个依赖两光子频率的径向因子 $S$，

$$
\mathcal M=S(\omega_1,\omega_2)\,\boldsymbol e_1^*\cdot\boldsymbol e_2^* .
$$

电子自旋和核自旋此阶是旁观者，假定无定向初态并对未分辨自旋求和。把两端对准同一直线的相反方向，理想光学系统有 $R(\phi)/R_{\rm open}=\cos^2\phi/2$。分母包含开放两臂的全部横偏振。若偏振不分辨而方向有夹角 $\gamma$，则 $\sum|\boldsymbol e_1\cdot\boldsymbol e_2|^2=1+\cos^2\gamma$。相比之下，第3272轮 Wilson 中性赝标量的背对背双光子振幅在两横轴上反对称，平行分析轴给零、正交给峰。这项检验区分两种可各自归一到相同强度的双光子源。[原子谱的推导](proof.md) · [Wilson 双光顶角](../3272/proof.md)

## 有限镜头口径会收进哪些光子

每只镜头半张角取作者记录的 $\theta=22.6^\circ$，两端光轴分别为 $\boldsymbol n_0=\pm\hat z$。采用理想共轴准直镜，将轴上的偏振分析方向 $\boldsymbol a$ 沿每条光线所在子午圈转至横截面。令 $\mu=\cos\vartheta$，$\boldsymbol\rho$ 为孔径内的径向横单位矢量，得到

$$
\boldsymbol k=\mu\boldsymbol n_0+\sqrt{1-\mu^2}\boldsymbol\rho,\qquad
\boldsymbol e_a=\boldsymbol a+(\boldsymbol a\cdot\boldsymbol\rho)
\left[(\mu-1)\boldsymbol\rho-\sqrt{1-\mu^2}\boldsymbol n_0\right].
$$

这保证 $\boldsymbol e_a\cdot\boldsymbol k=0$。在每个圆锥上按立体角平均，记 $A_a=\langle e_a e_a^t\rangle$、$P=\langle I-kk^t\rangle$。若偏振片两主轴的强度透射率为 $t_M,t_m$，则该臂的分析张量为 $T_a=t_mP+(t_M-t_m)A_a$。直接对两端独立收进的方向和偏振求和，得 $\mathrm{tr}(T_aT_b)/\mathrm{tr}(P_1P_2)$。由方位旋转对称性可写成

$$
\frac{R(\phi)}{R_{\rm open}}=\frac14[(t_M+t_m)^2+
F(\theta)(t_M-t_m)^2\cos2\phi].
$$

数值逐射线旋转两个分析轴，得到 $F=0.99597030$，与作者按几何函数所得 $0.996$ 一致。取其独立的 254 nm 透射率标定 $t_M=0.908\pm0.013,\ t_m=0.0299\pm0.0020$，对两臂采用同一组主轴透射率；对有效光谱带使用作者的代表波长近似。径向频谱因子在归一中消掉，前提是透射率以及角分布与能量的依赖在所选精度可忽略或已校正。更高精度的宽带分析需要两片各自随波长的曲线和探测效率。[作者的透射率、收光几何及绝对预报，第82、97–98页](https://dspace.stir.ac.uk/bitstream/1893/32373/1/Perrie-thesis.pdf#page=92)

| 两片夹角 | $0^\circ$ | $22.5^\circ$ | $45^\circ$ | $67.5^\circ$ | $90^\circ$ |
|---|---:|---:|---:|---:|---:|
| $R(\phi)/R_{\rm open}$ | 0.411902 | 0.355670 | 0.219914 | 0.084158 | 0.027926 |

预报差值 $\delta=[R(22.5^\circ)-R(67.5^\circ)]/R_{\rm open}=F(t_M-t_m)^2/\sqrt8$。将两个透射率标尺的误差视为相互独立，按两臂共用的标尺传播，得 $\sigma_\delta=0.00813$。与学位论文的实测量相比，相差 $0.35$ 个合成标准差。对于作者讨论的无增强与旋转对称等附加假设下的 Bell 界 $|\delta|\le1/4$，学位论文的实测量越界约 $1.7$ 个统计标准差。这组结果支持双电偶极偏振形状，检验精度和探测条件限制了对非定域性的结论。[学位论文第79–82页](https://dspace.stir.ac.uk/bitstream/1893/32373/1/Perrie-thesis.pdf#page=89) · [期刊勘误](https://doi.org/10.1103/PhysRevLett.54.2647.3)

另从附录 III 选取所有精确设在 $0^\circ$ 和 $90^\circ$ 的运行，只用逐次已扣背景且已作源强归一的计数率，按报告方差的倒数加权。9次平行设置给 $286.84\pm7.98$ 每小时，3次正交给 $6.37\pm9.46$ 每小时。扣背景后为负的一次也按原值纳入。两组暗／明比为 $0.0222\pm0.0330$，探测器模型预报 $0.0678$。这里的误差为假设各运行独立的统计量，未重建仪器系统误差或原始到达时标。这一端点检验直接判定平行光轴更亮；取绝对值的 $\delta$ 本身丢失了这个信息。[原始运行表，附录 III](https://dspace.stir.ac.uk/bitstream/1893/32373/1/Perrie-thesis.pdf#page=109)

这批真实氘原子数据和正文的氢紫外波段比例、类氢镍寿命检验使用不同样品与读头。偏振比主要检验跃迁张量及仪器校准，对绝对径向矩阵元、寿命和高 $Z$ 的相对论修正缺少独立约束。[独立输入](independent_inputs.json) · [逐射线复算](independent_check.py) · [独审数表](independent_results.json)
