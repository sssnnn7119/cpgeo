<a id="section-mapper"></a>

<a id="type-detail-surfacemapper"></a>

# 曲面映射与基函数

[内核目录](../cpp_kernel.md) · [声明](../../src/include/detail/surface_mapper.h) · [实现](../../src/kernel/detail/surface_mapper.cpp)

映射器对活跃支撑域计算归一化权重，并按控制点坐标的加权和求物理位置及导数。

设查询点为 $q$，节点为 $s_i$，支撑半径为 $r_i$。对 $t_i=\lVert q-s_i\rVert/r_i<1$ 的节点，原始权重为 $w_i=(1-t_i)^4(1+4t_i+10t_i^2+20t_i^3)$。活跃行内取 $B_i=w_i/\sum_j w_j$，物理位置为 $\sum_i B_i P_i$。一阶和二阶导数对同一归一化式求导，稀疏行的控制点顺序保持一致。

映射器从传入的 [`detail::SurfaceState`](types.md#type-detail-surfacestate) 读取几何和搜索索引。参考球和 UV 入口的导数都相对于固定 UV 图。分片平滑通过 `evaluate_in_chart()` 选择自己的局部坐标架。


<details>
<summary>完整类声明</summary>

```cpp
class SurfaceMapper
{
public:
    struct PositionWorkspace
    {
        std::vector<Index> m_control_indices;
        std::vector<double> m_weights;
    };

    [[nodiscard]] static Point3 evaluate_position(const SurfaceState &p_state, const Point3 &p_point);
    [[nodiscard]] static Point3 evaluate_position(const SurfaceState &p_state, const Point3 &p_point,
                                                  PositionWorkspace &p_workspace);

    [[nodiscard]] EvaluationResult evaluate_reference(
        const SurfaceState &p_state, std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] EvaluationResult evaluate_uv(
        const SurfaceState &p_state, std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] BasisValue basis_reference(
        const SurfaceState &p_state, std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] BasisValue basis_uv(
        const SurfaceState &p_state, std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;

    [[nodiscard]] EvaluationResult evaluate_in_chart(const SurfaceState &p_state,
                                                     std::span<const Point3> p_reference_points, const SphereFrame &p_frame,
                                                     EvaluationOrder p_order = EvaluationOrder::position) const;

private:

    [[nodiscard]] static BasisValue compute_basis_row(const SurfaceState &p_state,
                                                      const Point3 &p_reference_point,
                                                      const SphereFrame &p_frame, EvaluationOrder p_order);
};
```

</details>

<a id="mapper-public"></a>

## 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`evaluate_position`](#fn-cpgeo-detail-surfacemapper-evaluate-position) | 公有（`public`） | 计算一个参考球查询点的物理位置。 |
| [`evaluate_reference`](#fn-cpgeo-detail-surfacemapper-evaluate-reference) | 公有（`public`） | 按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`basis_reference`](#fn-cpgeo-detail-surfacemapper-basis-reference) | 公有（`public`） | 计算归一化权重与截至指定阶数的固定 UV 导数。 |
| [`evaluate_uv`](#fn-cpgeo-detail-surfacemapper-evaluate-uv) | 公有（`public`） | 按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`basis_uv`](#fn-cpgeo-detail-surfacemapper-basis-uv) | 公有（`public`） | 计算归一化权重与截至指定阶数的固定 UV 导数。 |
| [`evaluate_in_chart`](#fn-cpgeo-detail-surfacemapper-evaluate-in-chart) | 公有（`public`） | 使用分片自身的球极投影标架求值。 |

### 参考球查询

<a id="fn-cpgeo-detail-surfacemapper-evaluate-position"></a>

#### `evaluate_position`

```cpp
[[nodiscard]] static Point3 evaluate_position(const SurfaceState &p_state, const Point3 &p_point);
[[nodiscard]] static Point3 evaluate_position(const SurfaceState &p_state, const Point3 &p_point,
                                              PositionWorkspace &p_workspace);
```

**功能**　计算一个单位球查询点的物理位置。第一个重载为单次查询创建工作区。第二个重载复用调用方的 `PositionWorkspace`。其中 `m_control_indices` 接收[支撑域索引](support_index.md#fn-cpgeo-detail-supportindex-candidates)返回的活跃控制点编号，`m_weights` 按同一顺序保存归一化前的径向权重。[样条拟合](spline_exporter.md)在同一任务内连续求值配点或误差检查点时复用两个向量的容量。

**访问级别**　`SurfaceMapper` 的公有静态函数。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 曲面几何及其支撑域索引。 |
| `p_point` | 输入 | `const Point3 &` | 单位球上的查询坐标。 |
| `p_workspace` | 输入输出 | `PositionWorkspace &` | 第二个重载使用的工作区，每个并发任务独立持有一份。 |

**返回值**　`Point3`，模型坐标系中的物理位置。

<a id="fn-cpgeo-detail-surfacemapper-evaluate-reference"></a>

#### `evaluate_reference`

```cpp
[[nodiscard]] EvaluationResult evaluate_reference(
    const SurfaceState &p_state, std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何与搜索索引。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 单位球查询点 `[N,3]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](types.md#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

**异常**　`std::invalid_argument`。参考球北极支持位置求值，选择一阶或二阶导数时触发此异常。

<a id="fn-cpgeo-detail-surfacemapper-basis-reference"></a>

#### `basis_reference`

```cpp
[[nodiscard]] BasisValue basis_reference(
    const SurfaceState &p_state, std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重与截至指定阶数的固定 UV 导数，并按查询点顺序装配 CSR 行。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何及配套的参考域搜索索引。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。零阶支持北极查询。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](types.md#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

**异常**　`std::invalid_argument`。在固定参数图的北极查询一阶或二阶导数。

### 固定 UV 参数图查询

<a id="fn-cpgeo-detail-surfacemapper-evaluate-uv"></a>

#### `evaluate_uv`

```cpp
[[nodiscard]] EvaluationResult evaluate_uv(
    const SurfaceState &p_state, std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何与搜索索引。 |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的 UV 查询点 `[N,2]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](types.md#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

<a id="fn-cpgeo-detail-surfacemapper-basis-uv"></a>

#### `basis_uv`

```cpp
[[nodiscard]] BasisValue basis_uv(
    const SurfaceState &p_state, std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重与截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何及配套的参考域搜索索引。 |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的查询点 `[N,2]`，分量依次为 u、v。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](types.md#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

### 局部参数图求值

<a id="fn-cpgeo-detail-surfacemapper-evaluate-in-chart"></a>

#### `evaluate_in_chart`

```cpp
[[nodiscard]] EvaluationResult evaluate_in_chart(const SurfaceState &p_state,
                                                 std::span<const Point3> p_reference_points, const SphereFrame &p_frame,
                                                 EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　使用分片自身的球极投影标架求值。各阶批量求值共用位置累加循环，按指定阶数同步累加一阶和二阶导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 同一版曲面的几何及配套的参考域搜索索引。 |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，返回零阶至该阶的全部结果。 |

**返回值**　`EvaluationResult`。物理位置及对该局部参数图的指定阶次导数。

<a id="mapper-private"></a>

## 私有函数

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`compute_basis_row`](#fn-cpgeo-detail-surfacemapper-compute-basis-row) | 私有（`private`），静态（`static`） | 在一个参考球点计算归一化权重与截至指定阶数的局部导数。 |

### 稀疏权重装配

<a id="fn-cpgeo-detail-surfacemapper-compute-basis-row"></a>

#### `compute_basis_row`

```cpp
[[nodiscard]] static BasisValue compute_basis_row(const SurfaceState &p_state,
                                                  const Point3 &p_reference_point,
                                                  const SphereFrame &p_frame, EvaluationOrder p_order);
```

**功能**　在一个参考球点计算归一化权重与截至指定阶数的局部导数。

**所属类**　`cpgeo::detail::SurfaceMapper`。

**访问级别**　私有（`private`），静态（`static`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_state` | 输入 | `const SurfaceState &` | 参考节点、支撑半径及支撑域索引。 |
| `p_reference_point` | 输入 | `const Point3 &` | 单位参考球上的一个查询方向。 |
| `p_frame` | 输入 | `const SphereFrame &` | 指定切向基和投影极点的局部球极投影标架。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高阶数，包含零阶至该阶的全部结果。 |

**返回值**　`BasisValue`。单行结果，权重和导数按支撑域索引返回的控制点顺序排列。
