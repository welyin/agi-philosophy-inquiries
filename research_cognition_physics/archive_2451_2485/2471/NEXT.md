# 下一步与复算

优先检验原液氩光量读头在35—53 keVnr的尾部。使用独立标记的反冲，同时记录两个公开光量仓、未受理数和同一选择下的时间分布。46 keVnr的实例中，保持方差和均值的两点响应仍可给高/中比0.08387，远超名义纯及时 $^{40}$Ar 的0.00118843。靠单点分辨率不能关闭这个条件；若取得分布自由的尾界，可直接替换第3节的高斯积分。另一条工作是用两独立真反冲校准窗和留出的第三窗分别检验味强度与来源定标。[证明](proof.md) · [分味补充](flavor_calibration.md)

在项目根运行以下命令。通常只需第一条。第二条对已另行取得的合作组原包复验，重新从960格在束数据提取12个整数边际，并与归档的小表、归一和原件SHA-256一并比对。

~~~text
python research_cognition_physics/archive_2451_2485/2471/check.py --check
python research_cognition_physics/archive_2451_2485/2471/check.py --check --verify-source .tmp/round2471-cenns.zip
~~~

数据由合作组以6.12 GWhr归一。本轮从 ZIP 内 cenns10datarelease2020/Data/ 读取 datanobkgsub.txt、CENNS10AnlAEfficiency.txt 与 OneDProjections/energydata1d.txt；QF和分辨系数来自同目录 LArParametersAnlA.yaml。inputs.json 保存两行的一维数据原次序：仓中心、减稳态的数据、统计误差、合拟CEvNS、合拟BRN、两项合计、系统包络低/高。中央值已按合作组给定方式处理，未二次套用本底过采样系数。[官方发布](https://sites.duke.edu/coherent/data/) · [DOI](https://doi.org/10.5281/zenodo.3903810)
