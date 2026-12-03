# 参数图微分

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/utils/chart_derivatives.h) · [实现](../../src/cpp/src/utils/chart_derivatives.cpp)

在指定正交标架下计算逆球极投影的一阶及二阶导数，供基函数与物理映射应用链式法则。

## 输入与结果

设 $q$ 为参考球点，$p$ 为标架极点，$e_1,e_2$ 为切向基。每次调用使用同一组参考坐标和标架。

| 函数 | 输入约定 | 结果 |
| --- | --- | --- |
| `validate_query` | 参考点满足 $\lvert q\cdot q-1\rvert\le 10^{-9}$，导数阶取 0、1、2 | 检查坐标与阶数，越界时抛出 `std::invalid_argument` |
| `chart_first` | 单位球点与正交标架 | 雅可比矩阵，形状为 `[3,2]` |
| `chart_second` | 同一参考点、标架及其雅可比矩阵 | 海森张量，形状为 `[3,2,2]` |

令 $a=\lVert q-p\rVert^2/4$。雅可比矩阵第 $j$ 列为 $a e_j-(q\cdot e_j)(q-p)/2$。二阶实现对该式逐项求导。前两阶张量供映射器将空间基函数导数换算为参数图导数。

[局部球极参数图](sphere_frame.md) · [曲面映射与基函数](surface_mapper.md)
