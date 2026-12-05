# 第2767轮独立核验　单壳斜率、有限输运和第二背景

## 一层货的量热与聚焦

采用 $-+++$，取局部标尺 $l=(1,1)$、$n=(1,-1)$，皆未来向。静止钟的同时面上独立测到入射薄壳的能量面密度 $\sigma$，理想均匀径向零尘的应力为 $\sigma n\otimes n\,\delta(t+r_{\mathrm{loc}})$。沿出射束 $t=r_{\mathrm{loc}}=\lambda$ 的缩并给 $4\sigma\delta(2\lambda)$，从而 $J=\int T_{ll}d\lambda=2\sigma$。靶记录的必须是入射货的能量：捕获后须补上靶反冲、支持和未吸收物，读数取得时刻、入射同一面片的面积、发次及向上游的回溯都应独立登记。具有效应力、碰前热化不完整或切向源的其它货物不能仅凭末端温升套用本换算。取频标 boost $l'=e^y l,\ n'=e^{-y}n$，同一物理薄层在新钟同时面有 $\sigma'=e^y\sigma,\ b'=e^{-y}b$；$\smash{E=-4\pi r^2b\sigma}$ 对这项变化不变。在所取普通外区 $b<0$ 时 $E>0$。这给一个经事前测量的球面加权能源；将它识别为原对撞表可以相加的实物能量，仍须该表的独立来料收据。

在同一无焦仿射球面束，令 $x=\partial_\lambda r$，局部实测的 HG 聚焦与真实完整入源给 $r''=-rR_{ll}/2$ 以及本来料上的 $R_{ll}=\alpha T_{ll}$，或给相应积分误差。若 $r,b$ 在脉冲局部的变化受控，$\chi=-xb$ 的首阶跳变为 $b r\alpha\sigma= -\alpha E/(4\pi r)$。有界窗口比较时，
$$
\Delta\chi=-b_0\Delta x-x_{\rm out}\Delta b,\qquad
\left|\int(r-r_0)R_{ll}d\lambda\right|\le
\sup|r-r_0|\int |R_{ll}|d\lambda .
$$
所以仅有未加权的正负抵消残差，无法控制任意变化的半径权；也不能吞掉与壳同阶的 $\Delta b$。若通过测量原 $\chi$ 跳变再倒算用来“预测”的 $\sigma$，将失去两个物理读数的独立性。

独算真正有限厚度的均匀入层 $T_{ll}=2\sigma/d$。取 $k^2=\alpha\sigma/d$，则 $r(v)=r_0\cos(kv)+x_0\sin(kv)/k$ 逐层精确满足光学方程。对厚度递减的四个正窗口核准同一极限。更一般地，在局部光锥坐标取 $ds^2=-4du\,dv+[r(v)+u b(v)]^2 d\Omega^2$，即使固定 $u=0$ 的整个 $R_{vv}$、$r(v)$、入壳量热与前端 $b$，也可光滑改变独立函数 $b(v)$，直接移动末端 $\chi$。该度规留出检验 $\Delta b$ 的来源登记，只取小邻域的正半径，不另外要求其满足 Einstein 场方程。

## 从一处斜率可推广多远

固定同一物理球半径、标定背景 $a$、实物碰撞表、$\chi_a\ne0$ 和第2766轮的可达非零区间。由已核的乘法碰撞律，$\log(\chi/\chi_a)$ 在表的加性坐标 $J_a(m)=\int_a^m dz/v(z)$ 上为一条直线。一次独立弱脉冲给斜率 $-K$ 且 $v(a)=1$，故
$$
\chi(m)=\chi_a\exp[-KJ_a(m)/\chi_a],\qquad K=\alpha/(4\pi r).
$$
将该局部斜率当跨一点可迁移的结论，需要同一具名能源增量及同一对撞法则；处处预置 $R_{ll}=\alpha T_{ll}$ 会丢掉独立第二背景的留出意义。特别在给定 $v=1-\kappa(m-a)$ 的表族，实测另一个可达点也有 $-K$，对 $K,\kappa\ne0$、正 $v$、不同基点确实选出 $\kappa=K/\chi_a$。$\kappa=0$ 的常 $v$ 支在 $K\ne0$ 时指数斜率不会于另一点原样再现。

对任意可微表，两个斜率本身无法得全区线性。取 $a=0$、$b>0$，$\tilde\chi=\chi_a-Km+\gamma m^2(m-b)^2$，在足够小区间取非零 $\gamma$ 保持 $\tilde\chi>0,\tilde\chi'<0$。令 $\tilde v=-K\tilde\chi/(\chi_a\tilde\chi')$ 并在 $\tilde J$ 上以加法定义表。两点的值与斜率同线性候选，区间中其余实物对撞表及响应可辨。这一例没有改变已完整给定的同一张表。该结果既不能把物料的能量定义成几何质量，也未验证所有物种和非球对称条件的普适耦合。[独立程序](independent_check.py) · [结果](independent_results.json)
