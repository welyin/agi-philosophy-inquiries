# 源坐标、匹配规则与还可独立测量的量

作者2012年论文的图3来自 [arXiv v2 源包](https://arxiv.org/src/1203.1322v2) 中的 figure3.pdf。该文件的 SHA-256 为 b40d7f709d29befd1cb7bbc97c9d397e4745e056fcfd35cebda7457ed4b6823a。每个圆心由作者生成图时的平移运算符 cm 及 /M0 Do 标记放置，本文解码矢量指令的平移数值，不渲染或从像素取点。六个数据组依次为原子端三个相区及光端对应三个相区，图例另有四个单点对象。用作者的横轴0和1、纵轴0与10 kHz刻度定位，两端仅在同相区且横坐标差小于 $10^{-6}P_{\rm cr}$ 时配对。结果是已发表频率拟合标记的近似重建；激光频标的不确定度、拟合时的原始频谱和同发协方差需单独取得。[论文图3及图注](https://arxiv.org/pdf/1203.1322#page=3)

数据检查与图源重建可分开执行。日常检查只需现有 NumPy。若使用可选源包验据，传入已获取的同一版 arXiv 源包路径；内置运行时已有所需的 pypdf 与 pdfplumber。程序同时复查 PDF 哈希、六组坐标、刻度线和最大偏差处的两个误差棒。[输入](inputs.json) · [代码](check.py)

~~~powershell
& 'D:/workspace/agi-soca/.venv/Scripts/python.exe' research_cognition_physics/archive_3670_/3871/check.py --check
& 'C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' research_cognition_physics/archive_3670_/3871/check.py --check
~~~

正常相图2示例为 $P/P_{\rm cr}=0.65$，空腔泵失谐 $-18$ MHz，约 $1.6(2)\times10^5$ 个原子，探针0.5 ms，随后原子自由飞行7 ms。图3的三组失谐分别为约 $-19.8,-23.2,+15.1$ MHz，原子数约 $1.7(2)\times10^5$。图2的单条轨迹和图3随强度扫描的点分别登记。本轮以双读口各自拟合的共振频率互验，两者共享设备、泵强、时钟及部分拟合假设；没有把同时作图当作统计独立的证明。[实验设置](https://arxiv.org/pdf/1203.1322#page=2)

复验宜保留每发空腔探针、泵功率、相对相位与出射端计数，并给出同设置的原子飞行读数或匹配重复制备。预先指定频率模型，用某一端估参后预测另一端的整段谱形，另留出一个符号或功率。若要核实净能流，应记录有号频差及交换方向。若要验证平衡涨落关系，还要在同制备、同空间算符、相同频率校准下独立取得无驱动的有序与反有序关联或等价谱量。[已有空间积分规则与拟议检验](independent_review.md)
