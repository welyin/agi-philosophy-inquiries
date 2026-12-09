# 同一光滑异质束的三个上型 Yukawa 耦合为何全为零

## 问题与输入

第3161轮的 $k=4,8$ 均给三代及单对 Higgs 双重态。检验其最简四维超势 $Q_i u^c_j H_u$。取 Braun、Candelas、Davies、Donagi 在 $(n_1,n_2)=(3,4)$ 所算的光滑覆盖 Calabi–Yau 三重体 $\widetilde X$、自由 $\mathbb Z_{12}$ 商及秩五束 $V$。下文的 $G$ 表示原文的束限制到 $\widetilde X$；所有未注明的上同调均在覆盖空间。保留原文§4.3有限维映射的满秩条件。这是本轮真正用到的几何输入；原论文§5指出未计算 Yukawa。这里检验经典大半径、无额外场插入的全纯三线性积。[第3161轮](../3161/proof.md) · [原始束、上同调与条件](https://arxiv.org/pdf/1112.1097)

在该近似中，对 $a,b\in H^1(V)$ 和 $h\in H^1(\wedge^2 V^\ast)$，两个10与一个5的耦合是先作形式杯积与纤维反对称化，再同 $h$ 收缩，

$$
Y(a,b;h)=\operatorname{Tr}_{\widetilde X}\big\langle h,\;a\smile_{\wedge} b\big\rangle,\qquad
a\smile_{\wedge} b\in H^2(\wedge^2 V).
$$

$\operatorname{Tr}_{\widetilde X}$ 经全纯体积形式作用于 $H^3(\mathcal O)$。两个一次形式交换和两个 $V$ 纤维交换各带一个负号，故此映射对 $a,b$ 对称。此类几何消失定理有先例，但下面使用本束的两条特定诱导映射。[异质 Yukawa 的上同调计算](https://arxiv.org/abs/0904.2186) · [几何消失定理](https://arxiv.org/abs/2103.10454)

## 两条自然映射

记 $B=\bigoplus_{i=1}^{12}\mathcal O(D_i)$、$L=\mathcal O(\sum D_i)$。原文式(3.9)–(3.10)限制到 $\widetilde X$ 后为

$$
0\longrightarrow 6\mathcal O\longrightarrow B\longrightarrow G\longrightarrow 0,\qquad
0\longrightarrow V\xrightarrow{\;i\;}G\longrightarrow L\longrightarrow0 .
$$

第一列是向量束之间的短正合列。§4.2与附录A给 $H^1(B)=0$，且 $H^2(\mathcal O)=0$。长正合列中夹在这两个零之间的 $H^1(G)$ 必为零，故 $i_\ast a=i_\ast b=0$。这一点同时作用于覆盖空间的所有42个10态。[原文§3.2、§4.2及附录A](https://arxiv.org/pdf/1112.1097)

另一方面，$i^\ast:G^\ast\to V^\ast$ 诱导 $\wedge^2i^\ast$，原文式(4.9)取其核 $K_1$，即

$$
0\longrightarrow K_1\longrightarrow\wedge^2G^\ast
\xrightarrow{\;\wedge^2i^\ast\;}\wedge^2V^\ast\longrightarrow0.
$$

原文将式(4.8)对偶，得到 $0\to K_1^\ast\to G\otimes L\to L^2\to0$。在全局截面上的 $\mathbb C^{372}\to\mathbb C^{312}$ 映射经原作者多项式运算判为满射，又有 $H^1(G\otimes L)=0$。因此 $H^1(K_1^\ast)=0$，Serre 对偶给 $H^2(K_1)=0$。于是每个 $h$ 都有一个 $\widehat h\in H^1(\wedge^2G^\ast)$ 提升。这里需要的正是**由同一包含 $i$ 诱导**的满射，仅知道两个向量空间的维数相同不足以替代它。本轮复用发表的秩312，没有另行构造或重算该多项式矩阵。[原文式(4.4)–(4.10)](https://arxiv.org/pdf/1112.1097)

## 经典三线性积的结论

杯积、纤维外积以及对偶收缩都与束映射相容。对每个 $a,b,h$ 有

$$
Y(a,b;h)=
\operatorname{Tr}_{\widetilde X}
\big\langle \widehat h,\,
(\wedge^2 i)_*(a\smile_{\wedge} b)\big\rangle
=
\operatorname{Tr}_{\widetilde X}
\big\langle \widehat h,\, i_*a\smile_{\wedge} i_*b\big\rangle
=0 .
$$

等价地，$H^1(\wedge^2G^\ast)\twoheadrightarrow H^1(\wedge^2V^\ast)$ 的 Serre 对偶是 $H^2(\wedge^2V)\hookrightarrow H^2(\wedge^2G)$，因此 $a\smile_\wedge b$ 自身已是零类。用 Dolbeault 语言，在 $G$ 中可写 $i(a)=\bar\partial s$，其与闭的一次形式 $i(b)$ 的楔积是恰当形式；与闭的提升 $\widehat h$ 收缩后在无边界三重体上积分为零。局部代表可以非零。自由商的经典耦合由覆盖空间中的等变类配对并除以群阶，零值随之下降。

## 与只用荷的计算比较

上型 $Q,u^c,H_u$ 需要的束上同调特征在 $k=4$ 依次为 $(8,4,0)$，在 $k=8$ 为 $(4,8,0)$，每种选择的维数均为 $(3,3,1)$。两组在 $\mathbb Z_{12}$ 内每个矩阵元均允许。仅从等变对称张量出发，确可把任意 $3\times3$ 矩阵及其转置填在这两块，程序例的行列式为53。用原束实际的乘积，**两种选择的上型 Yukawa 矩阵同为零，秩均为0**。任意非奇异动能归一化都保持零秩。若只凭这些经典三线性耦合与上型 Higgs 真空值生成质量，整个上型质量矩阵也为零。[特征与有限检验](check.py) · [可复算结果](results.json)

程序还枚举覆盖空间中两个 Higgs 特征的全部对称允许槽位，分别为77与73；这些数仅比较群选择的宽松程度。辅助的三周期形式检验中，36个零总波数的导数项积分系数全部为零，而非零总波数的局部系数最高为23。此检验可核对“局部非零、总类为零”的计算，不充当原多项式秩或 Calabi–Yau 上同调的独立模拟。

## 经验范围与继续条件

实际顶夸克与 Higgs 的相互作用已有碰撞证据。ATLAS 在假设标准模型 Higgs 分支比时，13 TeV 的 $t\bar t H$ 截面为 $670\pm90\,{}^{+110}_{-100}$ fb，前后两项误差分别是统计与系统。该数值不能直接等同于紧化尺度的单个超势系数。它要求若想使此模型走到现实，必须说明有效顶夸克–Higgs 耦合的新增来源。得到正确的带荷轻谱和规范一圈斜率，并未预报出这一耦合。[ATLAS 原始测量](https://arxiv.org/abs/1806.00425)

在固定两条短正合列且上述几何秩保持的分支内，连续微调系数、切换 $k=4,8$ 或只改场的基底都无法打开这个树级项。在同一列中若想靠丛模跳跃打开它，至少要有目标 Higgs 分量无法从 $G$ 提升，即其连接像 $\delta h\in H^2(K_1)$ 非零。对任意点，可参与的独立 Higgs 方向数至多为 $\dim\operatorname{im}\delta$；当 $H^1(G\otimes L)=0$ 时又不超过 $312-\operatorname{rank}\Phi_{H^0}$，这里两个截面维数取当前分支的数值、改变时须重算。秩降一不保证出现耦合，更不保证给顶夸克正确强度。下型 $10\,\overline5\,\overline5$、重态交换后的高维项、世界面瞬子及改变真空后的轻谱各有不同的映射。本证明只决定上述经典上型积。
