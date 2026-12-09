# 3443独审　同一收缩弦环在离轴自由探针上产生横向位移

取 $R_0=c=1$，令环在源时刻 $\tau=0$ 达到最大半径。从保守世界面的所有分量直接求推迟度规，在观测点周围的**三维**空间差分。在 $(x,y,z)=(.4,0,1),\,t=\sqrt2$，得到 $R_{0x0z}=-.75473440\,GE/R_0^3$。一对原沿 $+z$、初始共动的自由粒子在长 $.2R_0$ 的保持窗后出现 $+x$ 横移，量为原小臂长的 $.01401355\,GE/R_0$。同一计算在 $x=0$ 独立重得主稿的轴向伸长，并给出两个等大的横向压缩。[程序](independent_check.py) · [结果](independent_results.json)

## 保留弦的有向动量流、拉力与完整过去光锥

取环的能量均匀参数 $\varphi$，平面极向基为 $\boldsymbol a=(\cos\varphi,\sin\varphi,0)$、$\boldsymbol b=\partial_\varphi\boldsymbol a$。位置为 $R_0\cos(\tau/R_0)\boldsymbol a$，径向速度 $v=-\sin(\tau/R_0)$。写 $u_\mu=(-1,v\boldsymbol a)$、$l_\mu=(0,\sqrt{1-v^2}\boldsymbol b)$。每份初始能量 $E\,d\varphi/(2\pi)$ 的应力密度权 $S_{\mu\nu}=u_\mu u_\nu-l_\mu l_\nu$。无端的周期边界使经世界面分部积分的 $\partial_\mu T^{\mu\nu}$ 正比于 $\partial_\tau^2\boldsymbol X-R_0^{-2}\partial_\varphi^2\boldsymbol X=0$。若令同一环永远保持转折半径和相同裸拉力，第二项仍存在，须另加真实向外支撑及其应力。[原始收缩环研究](https://doi.org/10.1103/PhysRevD.49.2752) · [受外力支撑的静环研究](https://doi.org/10.1103/PhysRevD.47.468)

对每个环点分别求 $t=\tau+s,\ s=|\boldsymbol x-\boldsymbol X(\tau,\varphi)|$，$\hat{\boldsymbol n}=(\boldsymbol x-\boldsymbol X)/s$。对推迟格林函数的源时积分产生雅可比，从而

$$
\bar h_{\mu\nu}=4GE\int_0^{2\pi}\frac{d\varphi}{2\pi}
\frac{S_{\mu\nu}}{s(1-\hat{\boldsymbol n}\cdot v\boldsymbol a)},\qquad
h_{\mu\nu}=\bar h_{\mu\nu}-\tfrac12\eta_{\mu\nu}\bar h^\alpha{}_\alpha .
$$

只要求被本次各过去光锥取到的源段符合该封闭运动，且所测区无额外到达的制备辐射或独立入射波。离轴中心点的发射时刻跨 $[-.275670,.265681]R_0$，不同方位在不同发射阶段。把所有方向同时冻结在最大半径会改变分子、分母和取时。[主研究](proof.md)

## 三方向曲率和两个独立的时窗

将观测点和时间分别微移，重求各方位推迟根再积分。线性阶真空曲率

$$
\mathcal E_{ij}=R_{0i0j}
=\tfrac12(h_{0j,i0}+h_{0i,j0}-h_{00,ij}-h_{ij,00})
$$

含真实空间混合导数。用 $48,96$ 个闭环方位、两档差分步长及 Richardson 外推，另算 $\partial^\mu\bar h_{\mu\nu}$ 和 $\mathcal E_{xx}+\mathcal E_{yy}+\mathcal E_{zz}=R_{00}$。前者各分量在 $3\times10^{-8}$ 内，后者在 $2\times10^{-7}$ 内为零，所有登记时刻均在源外。曲率单位为 $GE/R_0^3$。

|位置与发射阶段|$\mathcal E_{xx}$|$\mathcal E_{yy}$|$\mathcal E_{zz}$|$\mathcal E_{xz}$|
|---|---:|---:|---:|---:|
|轴上 $z=1,\tau=0$|+.707107|+.707107|−1.414214|0|
|同一轴点，$\tau=-.3$|+.395234|+.395234|−.790469|0|
|同一轴点，$\tau=+.3$|+1.368895|+1.368895|−2.737789|0|
|离轴 $x=.4,z=1,t=\sqrt2$|+.345865|+.782589|−1.128453|−.754734|

第二、三行具有相同的环半径、速度平方与静时能量，径向物质流符号相反，接收的潮汐幅度显著不同。两项并非同一时空点。轴上转折的横、纵潮汐之和为零来自源外真空；轴向单根伸长不能表明观察者所在处有正或负物质密度。

以离轴点为中心，在 $t=\sqrt2-.1$ 释放两只无电荷探针。一根无穷小臂初始沿 $z$，初相对速度为零。沿中心自由轨迹平行传输的正交尺上，在 $t_f=\sqrt2+.1$ 时，两阶小量 $b/R_0,GE/R_0$ 的首项为

$$
\frac{\Delta \xi^i}{b}=-\int_{t_f-.2}^{t_f}(t_f-t)\mathcal E_{iz}(t)\,dt .
$$

用两档时间求积得到 $(\Delta\xi^x,\Delta\xi^z)/b=(+.01401355,+.02151919)\,GE/R_0$。同样的宇宙时标在这项一阶积分中可替代中心固有时，误差为更高引力阶。实验需有可自由跌落的中性物料、法向测距和定向参考，保持臂长远小于曲率变化尺度并标定初速度。这个留出检验真实方向混合；未对有限粗臂、辐射反作用或近坍缩区作精度承诺。第3304轮的束缚态应力谱、第3439轮的切片约束均未提供这项离轴时域读数。[束缚态完整应力](../../archive_3281_3328/research_note_3304.md) · [3439初值约束](../research_note_3439.md)
