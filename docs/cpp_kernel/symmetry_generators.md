# 对称生成元

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/utils/symmetry_generators.h) · [实现](../../src/cpp/src/utils/symmetry_generators.cpp)

镜面法向或旋转轴确定单个物理空间等距变换，矩阵采用行优先齐次坐标格式。

在列向量约定下，齐次矩阵的前三行表示 $x\mapsto Rx+t$。镜面反射的行列式为 −1，旋转为 +1。面绕序据此调整。

设 $n$ 为单位法向，$a$ 为沿法向的平面偏置。反射将点 $x$ 映射到 $x-2(n^Tx-a)n$，对应 $R=I-2nn^T$、$t=2an$。绕单位轴 $v$ 旋转时，令 $\theta=2\pi/k$，其中 $k$ 为周期数。实现以 Rodrigues 公式构造线性部分

$$
R=\cos\theta\,I+(1-\cos\theta)vv^T+\sin\theta\,[v]_\times .
$$

$[v]_\times x=v\times x$。轴经过点 $c$ 时，平移项取 $(I-R)c$，因此轴上各点在变换下保持原位。

以下函数位于 `cpgeo::utils`，返回行优先 `std::array<double,16>` 齐次变换，平移在第四列，最后一行为 [0,0,0,1]。内核归一化方向，检查有限系数。参数越界或方向向量长度为零时抛出 `std::invalid_argument`。

## `symmetry_mirror_axis`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_mirror_axis(std::size_t p_axis, double p_offset);
```

**功能**　生成坐标镜面的齐次反射矩阵。指定轴为镜面法向，X 对应 YZ 平面，Y 对应 XZ 平面，Z 对应 XY 平面。偏置为对应坐标分量的值。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_axis` | `std::size_t` | 坐标方向编号，X 为 0，Y 为 1，Z 为 2。 |
| `p_offset` | `double` | 平面坐标，单位为模型长度。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。

## `symmetry_mirror_plane`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_mirror_plane(const Point3 &p_normal, double p_offset);
```

**功能**　生成任意平面的齐次反射矩阵。平面方程为 dot(unit(normal), position) = offset，输入法向在内核归一化。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_normal` | `const Point3 &` | 分量有限且长度大于零的法向 [3]。 |
| `p_offset` | `double` | 沿单位法向从原点量取的有符号距离，单位为模型长度。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。

## `symmetry_rotation_axis`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_rotation_axis(std::size_t p_axis, const Point3 &p_point,
                                                              std::size_t p_periods);
```

**功能**　生成绕坐标轴方向旋转的一个周期。转角为 2π / p_periods，正向采用右手定则。轴上一点决定轴的位置。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_axis` | `std::size_t` | 坐标方向编号，X 为 0，Y 为 1，Z 为 2。 |
| `p_point` | `const Point3 &` | 旋转轴上一点的物理坐标，原点为 Point3{}。 |
| `p_periods` | `std::size_t` | 整周等分数，至少为 2。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。

## `symmetry_rotation`

```cpp
[[nodiscard]] std::array<double, 16> symmetry_rotation(const Point3 &p_direction, const Point3 &p_point,
                                                         std::size_t p_periods);
```

**功能**　生成绕任意物理轴旋转的一个周期。轴由方向和轴上一点确定，转角为 2π / p_periods，方向采用右手定则。

| 参数 | C++ 类型 | 说明 |
| --- | --- | --- |
| `p_direction` | `const Point3 &` | 分量有限且长度大于零的轴方向 [3]，内核自动归一化。 |
| `p_point` | `const Point3 &` | 旋转轴上一点的物理坐标，原点为 Point3{}。 |
| `p_periods` | `std::size_t` | 整周等分数，至少为 2。 |

**返回值**　`std::array<double,16>`，本次生成的齐次变换。
