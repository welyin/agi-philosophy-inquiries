# 独立核验　局域可制备的中性探头如何响应同一张量场

对主证明的实数、长波、静电极限作独立变分。给定对称无迹场和矢量高斯律 $\partial_iE_{ij}=\rho_j$，在全空间取衰减边界，最小化 $U\int E_{ij}E_{ij}/2$。记 $D$ 为散度，$P_L=kk^T/k^2,P_T=1-P_L$。将 $k_{(i}v_{j)}$ 投影到无迹对称张量得到 $DD^\dagger=k^2(P_T/2+2P_L/3)$。最小值为 $U\langle\rho,(DD^\dagger)^{-1}\rho\rangle/2$，实空间核为

$$
G_{jl}(r)=\frac{7\delta_{jl}+n_jn_l}{16\pi r},\qquad n=\mathbf r/r .
$$

形式矢量单极有 $1/r$ 核。局部从零场加入有限扰动还需总矢量荷为零、偶极矩阵对称无迹。选单位积分的半径 $a$ 均匀球 $f_a$，令 $\rho_j=-P_{ij}\partial_i f_a$，其中 $P=P^T$ 且 $\operatorname{tr}P=0$。它可与局部场改变量 $E=-P f_a$ 同时放入高斯账。面积分的表面矢量荷密度为 $3(Pn)_j/(4\pi a^3)$。建立后让场松弛至给定源的最低能，两个分离探头的连接能为两源对 $UG$ 的交叉积分。这里选了源、支持装置及边界条件，并没有给出从真空仅靠无源交换造出外物料的许可。

对点偶极 $P,Q$ 求 $-P_{ij}Q_{kl}\partial_i\partial_kG_{jl}$，在 $U/(16\pi r^3)$ 单位下得到 $6P:Q-12(Pn)\cdot(Qn)-15(nPn)(nQn)$。球外 $G$ 为双调和，球均值恰为 $G+a^2\Delta G/10$，且 $\Delta G_{jl}=-2\partial_j\partial_l(1/r)/(16\pi)$。取两个探头 $P=Q=\operatorname{diag}(-1,-1,2)/\sqrt3$，其轴与中心连线夹角给 $z=\cos^2\theta$。半径分别 $a,b$，$h=(a^2+b^2)/10$，在 $r>a+b$ 得精确连续读数

$$
E_{\rm cross}=\frac{U}{16\pi}\left[\frac{3+18z-45z^2}{r^3}
+\frac{2h(27-270z+315z^2)}{r^5}\right].
$$

固定 $U=1,a=.6,b=.8$，沿轴和垂直轴在 $r=3$ 分别得 −0.0165050、+0.00265258，在 $r=5$ 分别为 −0.00372805、+0.000511842。独立球面积分从原矢量核重算九个读数，保留了表面各角度的正负源。响应取决于制备的矢量偶极矩和方向。这个检查取连续静态能量最小值，有限格整数门与两种传播偏振仍由主证明另行检验。未耦合的旁观者可张量保留。把一般内部能变投为此类源仍需指定物料如何参与高斯律。[输入](independent_inputs.json) · [球面积分](independent_check.py) · [逐项结果](independent_results.json) · [格点证明](proof.md)
