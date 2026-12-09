# 独立温控和角控复算

从作者的 Source_Data.xml 取全部34场的日期、腔温均值与散布、模频、品质因子及两杆角抖动统计，按日期排序。摄氏温度作训练自变量，频率由 rad/s 除以 $2\pi$ 得到。冻结19场普通最小二乘斜率、截距，给后15场逐日预报；固定训练频率作为对照。拟合的单模频率用作独立仪器读数的检验值，未从光干涉数据重新认定绝对温标。2月两次转向相位下界直接取[3835留出](../3835/results.json)，该范围采用同向振幅、相位各自两档散布的约定。

从[原作者 XML](https://www.research-collection.ethz.ch/server/api/core/bitstreams/84f71215-e272-4450-8b6c-297807abc69f/content)下载源文件后，在本目录运行：

    python -B independent_check.py --check --source-xml Source_Data.xml

只核算已保存的小表时省去源文件参数。输出中温漂均方根是留出残差；角抖动部分为条件预算，不把窗内的样本散布当作仪器全部系统误差。
