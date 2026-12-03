# 同一三件收据对热相互作用的检验

**待检验的命题。** 第2575—2576轮用极化三件标定了六态物料内部的三态与双态分工。现在给六份独立同制备的正定态 $\rho$。六件行列式收据只看 $\det\rho$。即使这个收据与整条能谱都相同，能否用原三件仪器辨别实际热平衡是否尊重那一分工？额外许可包括跨两组三件的整组交换奇偶测量、六份独立供料和同一标定。只在另有温标和孤立 Gibbs 身份时解释为能量结论。

## 用一次有正负号的收据检验

令 $R=\wedge^3\rho$ 为 $\rho^{\otimes3}$ 在20维反对称部门的限制，保留原概率归一。$P$ 是该部门内已标定的四维投影（三态全反对称、双态全对称），$D=I_{20}-P$。在两组三件上先读整组三件换位的奇偶，再查两组均反对称且恰好一组属 $P$。后者的无序投影 $M=P\otimes D+D\otimes P$ 与整组换位 $S$ 对易。以全部六件启动为分母，联合概率与半差为

$$
p_\pm=\operatorname{tr}(PR)\operatorname{tr}(DR)\ \pm L,\qquad
L=(p_+-p_-)/2=\operatorname{tr}(PRDR)=\|DRP\|_F^2 .
$$

这由 $\operatorname{tr}[(A\otimes B)S]=\operatorname{tr}(AB)$ 直接得到。若先写下哪一组属 $P$ 并留下可区分的记录，会消去无序混合事件的这项干涉。六件具有跨批关联时，双组三件的输入也可能偏离 $R\otimes R$；第2579轮的边缘测试与批次重排给出了具体约束。[第2575轮](../research_note_2575.md) · [第2576轮](../research_note_2576.md) · [第2579轮](../research_note_2579.md)

## 收据为零的充要条件

对任意自伴六维矩阵 $H$，记 $G(H)=d\Gamma_3(H)$ 为三位置之和在反对称部门的限制。$H_{\rm int}$ 是在 Hilbert–Schmidt 内积下除去 $H_c\otimes I+I\otimes H_w$ 后的余项。投到后一子空间的公式是

$$
E(H)=\tfrac12\operatorname{tr}_{w}H\otimes I_2+
 I_3\otimes\tfrac13\operatorname{tr}_{c}H-\tfrac16\operatorname{tr}(H)I_6 .
$$

有 $\|DG(H)P\|_F^2=(4/3)\|H_{\rm int}\|_F^2$。可加项保 $P$。对剩下的无迹自伴张量 $A\otimes B,C\otimes E$，$PG(A\otimes B)P=0$，因为颜色单态在每个位置的均值为零。在 $P/4$ 下，颜色同位置、不同位置的交叉二阶期望分别是 $\operatorname{tr}(AC)/3,-\operatorname{tr}(AC)/6$；双态相应为 $\operatorname{tr}(BE)/2,+\operatorname{tr}(BE)/6$。后一式来自两双态对称投影除以三，前一式来自两三态反对称投影除以三。三项同位置、六项异位置之和为 $\operatorname{tr}(AC)\operatorname{tr}(BE)/3$；再乘秩四。双线性展开即得一般式。

正定性给出 $\log R=G(\log\rho)$。$L=0$ 当且仅当 $[P,R]=0$，亦当且仅当 $[P,\log R]=0$。上述恒等式说明此事等价于 $\log\rho$ 为可加项，归一化后恰是 $\rho=\rho_c\otimes\rho_w$。在同一孤立 $H$ 的 Gibbs 身份已独立建立时，$\log\rho=-\beta H-\log Z$，一次有限且非零的已知 $\beta$ 即检验 $H_{\rm int}=0$。在这个类别中同一 $H$ 的各温度均因子化，配分函数相乘，热容相加，六件根率为 $(\det\rho_c)^2(\det\rho_w)^3$。能量零点任取，两个局域项之间可以互移常数。

## 有限残差怎样限制相互作用

设 $a,b$ 为 $R$ 的最小、最大本征值，可取 $\rho$ 三个最小、三个最大本征值的乘积。在 $R$ 的本征基中，对数的差商落在 $[1/b,1/a]$。由 $\|[R,P]\|_F^2=2L$ 与上述恒等式，

$$
\frac{\sqrt{3L}}{2|\beta| b}\ \leq\ \|H_{\rm int}\|_F\
\leq\ \frac{\sqrt{3L}}{2|\beta| a}.
$$

用于实测时要将签名收据的置信区间和独立谱界代入。低温的 $a$ 很小时，上界会明显变弱。满秩、标定和 Gibbs 身份的误差须单独控制；这里的精确等号属于模型命题。持续连接热浴的边缘态给有效的 $-\log\rho/\beta$；其裸哈密顿量的识别需要额外实验。[有限浴独审](independent_review.md)
