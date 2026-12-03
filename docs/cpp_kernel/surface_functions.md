<a id="section-coordinates"></a>

# 固定 UV 坐标变换

[内核目录](../cpp_kernel.md) · [声明](../../src/cpp/include/utils/surface_functions.h) · [实现](../../src/cpp/src/utils/surface_functions.cpp)

固定标架的极点为参考球北极。两个批量入口在单位球坐标与二维参数坐标间转换。

令 $D=u^2+v^2+4$，逆映射为 $(4u/D,4v/D,(u^2+v^2-4)/D)$。参数原点映射到南极。各返回数组的首维与查询批次逐行对应。

<a id="fn-cpgeo-reference-to-uv"></a>

## `reference_to_uv`

```cpp
[[nodiscard]] std::vector<Point2> reference_to_uv(std::span<const Point3> p_reference_points);
```

**功能**　用 (2x,2y)/(1−z) 将单位球点投影到固定 UV 参数图。

**作用域**　`cpgeo`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。 |

**返回值**　`std::vector<Point2>`。按查询顺序排列的 UV 坐标 `[N,2]`。

**异常**　`std::invalid_argument`。查询批次包含北极。

<a id="fn-cpgeo-uv-to-reference"></a>

## `uv_to_reference`

```cpp
[[nodiscard]] EvaluationResult uv_to_reference(std::span<const Point2> p_uv_points,
                                               EvaluationOrder p_order = EvaluationOrder::position);
```

**功能**　从固定 UV 参数图提升到参考球，并计算指定阶次的导数。

**作用域**　`cpgeo`，命名空间函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的查询点 `[N,2]`，分量依次为 u、v。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，返回零阶至该阶的全部结果。 |

**返回值**　`EvaluationResult`。参考球位置及截至指定阶数的导数。省略的导数对应空数组。
