# 整个平衡参数矩形上的有号角导数

保持内边耦合器比例 $D$ 不动。对第 3417 轮已证含有共同根的**整个**矩形 $0.062\le s=\tan\theta\le0.065,\ 0.624\le D\le0.643$，连续布里渊区积分给出

| 每弧度导数 | 向外取整的区间 |
|---|---:|
| $\partial_\theta F,\quad F=M-c_m^2\epsilon$ | $[1.24537,\ 1.97997]$ |
| $\partial_\theta M$ | $[-0.90058,\ -0.53936]$ |
| $\partial_\theta\epsilon$ | $[-0.02509,\ -0.00452]$ |

所以共速处的一阶几何响应可以区分。因为 $\epsilon,M>0$，在任何共速点有 $\partial_\theta(c_g^2-c_m^2)=F_\theta/\epsilon>0$ 和 $\partial_\theta\log(c_g^2/c_m^2)=F_\theta/M>0$。弱静磁源给转子的夹持力矩是 $-\tfrac12M_\theta B^2+o(B^2)$，也有确定的正号。证书不依赖浮点求出的某个角恰好等于共同根。[完整区间](derivative_results.json) · [对应物理操作](proof.md)

## 从原带能和原电流矩阵元求导

每个绝对质量包括其两个有号内部伙伴。设 $X_i=f_i^2,\ G_i=(\partial_{k_i}f_i)^2,\ w=m^2+\sum_iX_i$，$v^2=c_m^2=4(1-3s)^2/(1+s^2)$。对 $t=\sin^2 k_i,\ A=3-4t,\ C=1-4t$，可在实求积节点直接用

$$
X_i=\frac{4t(1-sA)^2}{1+s^2},\quad
\dot X_i=-\frac{8t(1-sA)(s+A)}{1+s^2},\qquad
G_i=\frac{4(1-t)(1-3sC)^2}{1+s^2},\quad
\dot G_i=-\frac{8(1-t)(1-3sC)(s+3C)}{1+s^2}.
$$

点号均为固定 $D$ 时的 $\partial_\theta$，已包括 $ds/d\theta=1+s^2$。质量 $m=Du(\cos\theta+\sin\theta)$ 随角改变，所以 $\dot w=2m\dot m+\sum_i\dot X_i$。写 $Q=X_xX_y/w^2,\ Y=X_y/w,\ P=1/(4w^{3/2})$。单质量被积项为 $M_m=P G_xG_y(1-5Q)$、$\epsilon_m=P G_y(1-Y)$。对这两式逐项求导，最后求 $F_\theta=M_\theta-v^2\epsilon_\theta-\dot v^2\epsilon$，其中 $\dot v^2=-8(1-3s)(s+3)/(1+s^2)$。只观察磁系数的一项导数不足以得出两种速度的相对变化。[原规范核](../3417/independent_review.md) · [计算](derivative_certificate.py)

## 连续积分误差和有限角交叉检验

程序使用 $320^3$ 周期求积。每轴经反射后有 81 个不同 $t$ 节点，使用前轮基于有理级数的三角界和向外舍入的区间运算。$\epsilon_\theta$ 的整盒包围额外把参数矩形均分为 $4\times4$ 小块，取并集的包络。为包含节点之间的积分，对每个动量单独延伸至 $|\operatorname{Im}k|\le0.12$，其余保持实数。整个参数矩形有 $\operatorname{Re}w>0.08$、$|f|<2.20$、$|\partial_\theta f|<2.30$、$|\partial_k f|<2.50$、$|\partial_\theta\partial_k f|<6.60$、$|\dot w|<34$。因此 $|X|<4.84,\ |\dot X|<10.12,\ |G|<6.25,\ |\dot G|<33$。把这些界代入显式导数，对每个质量用 $5\times10^{10},10^7,6\times10^{10}$ 分别界住 $M_\theta,\epsilon_\theta,F_\theta$ 的被积函数。解析带的三轴混叠误差至多为该上界乘 $6/(e^{38.4}-1)$；代码保守采用分母 $4\times10^{16}$，另计区间求和舍入。

作为数值复核，固定 $D=0.63344563393$，从 $\theta=0.06346488749$ 向两侧各移 $10^{-4}$ 弧度。单独求每个夹持角的零场核，给出 $F=-0.0001612304,\ +0.0001611867$；中心差商 $F_\theta=1.6120853,\ M_\theta=-0.7185112,\ \epsilon_\theta=-0.0149210$。这些中心差商未参与上表证书。[两侧完整读数](derivative_results.json)

## 两个推论

1. **矩形内恰有一个同时零力矩、共速的解。** 记 $\tau=-\partial_\theta e_0$，$K=-\partial_\theta\tau$。第 3417 轮已证每条固定 $D$ 线上两端 $F$ 异号，故由 $F_\theta>0$ 可沿整个 $D$ 区间定义唯一角 $\theta_F(D)$。直接对 $\tau=\sum_m\langle \dot w/(2\sqrt w)\rangle$ 求 $D$ 导数，单质量被积项为 $[2m\dot m-\dot w\, m^2/(2w)]/(D\sqrt w)$。同一解析带内取上界 $2\times10^4$，得到 $\tau_D\in[1.55081,1.76279]$。合并前轮整个矩形的 $K$ 和 $F_D$ 界，沿 $F=0$ 有 $d\tau/dD=\tau_D+K F_D/F_\theta\in[1.50316,1.78994]$。在两条固定 $D$ 的边上，物理力矩取相反符号。沿曲线严格上升的力矩因此恰有一个零点。唯一性限于所列矩形。[存在证书及边界符号](../3417/independent_review.md)
2. **磁源诱发的形变会穿向特定一侧。** 对主文的分步协议，在弱场建立新平衡后夹紧、撤去磁源并在新角重新制备零场满海。若静磁能的弱场展开在该处可对角求导，则 $\lim_{B\to0}[\theta(B)-\theta_*]/B^2=-M_\theta/(2K)\in[0.22194,0.45312]$，接着测到的 $\lim_{B\to0}F(\theta(B),D)/B^2\in[0.27640,0.89716]$。磁场保持在线时，原本载流子和探测波还有直接的磁场依赖，需要另行测量这些项。上述系数是本模型在指定操作下的推论。[几何位移、静磁场源和读出次序](proof.md)
