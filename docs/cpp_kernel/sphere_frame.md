<a id="ref-utils-sphere-frame"></a>

# 局部球极参数图

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/utils/sphere_frame.h) · [实现](../../src/cpp/src/utils/sphere_frame.cpp)

切向基与极点构成局部正交标架。投影和提升在同一标架中互为逆映射。

对标架 $(e_1,e_2,p)$ 及单位球点 $q$，参数坐标为 $4(q\cdot e_1,q\cdot e_2)/\lVert q-p\rVert^2$，定义域满足 $\lVert q-p\rVert>0$。提升时以 $\max(2,|u|,|v|)$ 缩放分量，再计算归一化分母。

<a id="fn-cpgeo-utils-project-to-chart"></a>

## `project_to_chart`

```cpp
[[nodiscard]] Point2 project_to_chart(const Point3 &p_point, const SphereFrame &p_frame);
```

**功能**　将单位球方向投影到指定的局部球极参数图。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_point` | 输入 | `const Point3 &` | 用于局部投影的单位向量，取值范围为投影极点以外的参考球点。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |

**返回值**　`Point2`。沿第一和第二切向基的两个图坐标。

<a id="fn-cpgeo-utils-lift-from-chart"></a>

## `lift_from_chart`

```cpp
[[nodiscard]] Point3 lift_from_chart(const Point2 &p_chart_coordinates, const SphereFrame &p_frame);
```

**功能**　将局部球极参数图中的点提升到参考球。

**作用域**　`cpgeo::utils`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_chart_coordinates` | 输入 | `const Point2 &` | 给定标架下的一对局部 UV 坐标。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |

**返回值**　`Point3`。参考球坐标系中的单位向量。
