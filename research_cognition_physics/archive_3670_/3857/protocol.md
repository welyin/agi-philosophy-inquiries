# 校准、留出与可重做的物理检验

本轮使用 Zhang 等的正质量制备，10个原子、9根编码规范键，$m/\kappa\simeq4$，$\kappa/h$ 约50 Hz；在0.5 ms内淬火。交错势 $\delta$ 代表背景能量 $\chi$，近共振关系为 $\kappa\simeq\sqrt2 J$、$2m=\Delta-U$，$g^2(\theta-\pi)/(2\pi)=\chi$。因此 $\chi/\kappa$ 本身是受控输入，且不给定 $g$ 就不能单独反推出基本角度 $\theta$。成像前拆分双占据，作者按总原子数和全部局部高斯约束后选。图3a和S5b、S7沿用作者发布的横坐标；本轮不需把表内数换算为秒。[原论文](https://doi.org/10.1038/s41567-024-02702-x) · [实验制备与测量](https://arxiv.org/html/2306.11794)

| 用途 | 原始工作表及列 | 允许使用的读数 |
|---|---|---|
| 同批重建 | Fig 2a的C:L与Fig 3a的A:C | 六个背景的十站平均数、弦长均值和标准误 |
| 五个正背景的留出 | Extended Data S5b的A:G | 洁净模型的六条曲线；只用零场实测窗定标统一衰减 |
| 选无序幅度 | S7a的A:F与Fig 3a零场 | 零场13个实测时刻与$d/\kappa=0,0.10,0.20,0.24,0.29$ |
| 整套无序模型迁移 | S7b的A:C、F:H与Fig 3a第二组 | 选择$d=0.24\kappa$后，在$\chi=0.10\kappa$比较原预测与实测 |

S7b含有与Fig 3a相同的实验数据副本；程序仅从Fig 3a读一次，并把S7b中的数值模拟及其采样标准误作为预测输入。在S7a零无序曲线和S5b洁净曲线的细节上，作者两表的初值和实现细节有所差异。表内保留各自的RMSE，二者不互换。其他四个正背景缺含同一无序强度的对应出版表，单系数检验不能代替它们的无序动力学检验。[数据集](https://doi.org/10.5281/zenodo.13733573)

## 复算

在本目录运行以下命令。两套项目既有Python均已通过普通检查；任选其中一个即可复算。离线输入内保留实测原行和数值曲线在实测时刻两侧的原行。若要重新提取源表，需含openpyxl的运行时和同一数据集的四个原始XLSX。

~~~powershell
& 'D:/workspace/agi-soca/.venv/Scripts/python.exe' check.py --check
& 'C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' check.py --check
& 'C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' check.py --check --import-source (Join-Path $env:TEMP 'cogphys-zhang-natphys-13733573')
~~~

## 可区分的下一次实测

对零背景和最大背景以相同时间分布制备原态，冻结跃迁并对交错子晶格施加同一微小能量改变量。由独立校准的探针或功计另外读取原子吸收的超额功，并用真空同样操作扣底。当前窗预测两个背景的平均超额功之差为 $2.1194\,\Delta\delta$，符号按本文第1站选取。探针需校准十站光场权重、势差和开关时序，并分别报告后选成功率、失败分支及读出噪声。仅再次测出占数然后代回本轮公式不算新增功读数。在强度较小的背景，测量相同装置的实际静态势误差分布，再用它预测整段时间波形，可区分统一幅度衰减和空间无序模型。[推导](proof.md)
