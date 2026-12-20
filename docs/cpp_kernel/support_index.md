<a id="type-detail-supportindex"></a>

# 支撑域索引

[内核目录](../cpp_kernel.md) · [声明](../../src/include/detail/support_index.h) · [实现](../../src/kernel/detail/support_index.cpp)

索引以单位球弦长为距离，利用八叉树定位查询点的叶块，返回支撑球覆盖该点的控制点编号。

给定参考点 $q$、节点 $s_i$ 与弦长半径 $r_i$，收录条件为 $\lVert q-s_i\rVert<r_i$。粗筛采用平方距离。支撑边界附近以直接弦长复核，保持开球判据。

索引由单位球节点和对应的支撑半径构建。它随参考域保存在 `SurfaceState` 中，移动构造和移动赋值转移加速结构的所有权。候选控制点查询只读访问索引。


**成员数据**

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_impl` | `std::unique_ptr<SupportIndexImpl>` | 独占持有私有实现对象。 |

<details>
<summary>完整类声明</summary>

```cpp
class SupportIndex
{
public:
    SupportIndex(std::span<const Point3> p_reference_nodes, std::span<const double> p_thresholds);

    ~SupportIndex();

    SupportIndex(SupportIndex &&p_other) noexcept;

    SupportIndex &operator=(SupportIndex &&p_other) noexcept;

    [[nodiscard]] std::vector<Index> candidates(const Point3 &p_reference_point) const;
    void candidates(const Point3 &p_reference_point, std::vector<Index> &p_result) const;

private:
    struct SupportCell
    {
        std::size_t m_first_child = 0;
        std::size_t m_begin = 0;
        std::size_t m_end = 0;
    };

    struct SupportIndexImpl
    {
        std::vector<Point3> m_nodes;
        std::vector<double> m_radii;
        std::vector<double> m_squared_radii;
        std::vector<SupportCell> m_cells;
        std::vector<Index> m_leaf_indices;
    };

    std::unique_ptr<SupportIndexImpl> m_impl;
};
```

</details>

<a id="support-index-public"></a>

## 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`SupportIndex`](#fn-cpgeo-detail-supportindex-supportindex) | 公有（`public`） | 根据参考球节点及支撑半径建立独立持有的搜索索引。 |
| [`~SupportIndex`](#fn-cpgeo-detail-supportindex-destruct-supportindex) | 公有（`public`） | 释放索引持有的加速结构。 |
| [`SupportIndex（移动构造）`](#fn-cpgeo-detail-supportindex-supportindex-move) | 公有（`public`） | 从源索引转移加速结构的所有权。 |
| [`operator=`](#fn-cpgeo-detail-supportindex-operator-assign) | 公有（`public`） | 将源索引的加速结构转移给当前索引。 |
| [`candidates`](#fn-cpgeo-detail-supportindex-candidates) | 公有（`public`） | 查询一个单位球点所在区域的候选控制节点。 |

<a id="fn-cpgeo-detail-supportindex-supportindex"></a>

### `SupportIndex`

```cpp
SupportIndex(std::span<const Point3> p_reference_nodes, std::span<const double> p_thresholds);
```

**功能**　根据参考球节点及支撑半径建立独立持有的搜索索引。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_nodes` | 输入 | `std::span<const Point3>` | 与控制点逐一对应的单位参考球节点。 |
| `p_thresholds` | 输入 | `std::span<const double>` | 按节点排列的支撑半径，采用单位球弦长。 |

**返回值**　构造函数，结果为当前实例。

<a id="fn-cpgeo-detail-supportindex-destruct-supportindex"></a>

### `~SupportIndex`

```cpp
~SupportIndex();
```

**功能**　释放索引持有的加速结构。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　析构函数。

<a id="fn-cpgeo-detail-supportindex-supportindex-move"></a>

### `SupportIndex（移动构造）`

```cpp
SupportIndex(SupportIndex &&p_other) noexcept;
```

**功能**　从源索引转移加速结构的所有权。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `SupportIndex &&` | 提供加速结构的源索引，所有权转入当前实例。 |

**返回值**　移动构造函数，结果为当前实例。

<a id="fn-cpgeo-detail-supportindex-operator-assign"></a>

### `operator=`

```cpp
SupportIndex &operator=(SupportIndex &&p_other) noexcept;
```

**功能**　将源索引的加速结构转移给当前索引。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `SupportIndex &&` | 提供加速结构的源索引，所有权转入当前实例。 |

**返回值**　`SupportIndex &`。完成所有权转移后的当前索引引用。

<a id="fn-cpgeo-detail-supportindex-candidates"></a>

### `candidates`

```cpp
[[nodiscard]] std::vector<Index> candidates(const Point3 &p_reference_point) const;
void candidates(const Point3 &p_reference_point, std::vector<Index> &p_result) const;
```

**功能**　查询一个单位球点所在区域的候选控制节点。两个重载按原始控制点编号顺序返回满足开球判据的索引。带有 `p_result` 的重载将向量长度调整为当前叶块的条目数，原位筛选后缩至活跃条目数，后续查询复用已分配的容量。

**所属类**　`cpgeo::detail::SupportIndex`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_point` | 输入 | `const Point3 &` | 单位参考球上的一个查询方向。 |
| `p_result` | 输出 | `std::vector<Index> &` | 第二个重载使用的索引缓冲区，由当前调用方独占。 |

**返回值**　第一个重载返回独立持有的 `std::vector<Index>`，第二个重载返回 `void` 并覆盖 `p_result`。并发查询各自持有结果缓冲区。

<a id="ref-detail-support-index-impl"></a>

## 私有类型

### `SupportIndex::SupportIndexImpl`

[头文件](../../src/include/detail/support_index.h)

```cpp
struct SupportIndexImpl
{
    std::vector<Point3> m_nodes;
    std::vector<double> m_radii;
    std::vector<double> m_squared_radii;
    std::vector<SupportCell> m_cells;
    std::vector<Index> m_leaf_indices;
};
```

**访问级别**　`SupportIndex` 的私有（`private`）嵌套结构体。

**功能**　保存一版参考参数化的八叉树。构建时将支撑球登记到与其相交的子块，点查询沿一条路径进入叶块。叶块中的控制点按原编号排列，该顺序用于位置、权重和导数的累加。划分深度和索引复制总量设有上限。

| 字段 | 作用 |
| --- | --- |
| `m_nodes`、`m_radii` | 参考节点及弦长支撑半径，按控制点编号排列。 |
| `m_squared_radii` | 平方距离筛选使用的半径平方。支撑边界附近使用弦长与原半径作严格比较。 |
| `m_cells` | 根块及按八个一组连续存储的子块。 |
| `m_leaf_indices` | 各叶块的候选控制点编号，按块连续存储。 |

<a id="type-detail-supportcell"></a>

### `SupportIndex::SupportCell`

[头文件](../../src/include/detail/support_index.h)

```cpp
struct SupportCell
{
    std::size_t m_first_child = 0;
    std::size_t m_begin = 0;
    std::size_t m_end = 0;
};
```

**访问级别**　`SupportIndex` 的私有（`private`）嵌套结构体。

**功能**　记录一个八叉树块的子块或叶块索引区间。

| 字段 | 作用 |
| --- | --- |
| `m_first_child` | 分支的第一个子块编号，零表示叶块。 |
| `m_begin`、`m_end` | 叶块在 `m_leaf_indices` 中的半开区间。 |
