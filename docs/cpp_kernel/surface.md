<a id="section-surface"></a>

<a id="type-surface"></a>

# 曲面入口

[内核目录](../cpp_kernel.md) · [声明](../../src/include/cpgeo/cpgeo.h) · [实现](../../src/kernel/cpgeo/cpgeo.cpp)

CPGEO 持有当前几何状态，用读写锁协调批量查询、候选构建和状态提交。

`cpgeo::CPGEO` 表示一个闭合零亏格曲面，直接持有曲面状态、读写锁以及构建、映射、重建、对称四个组件。几何查询返回独立结果。控制网格、重建与对称更新在成功后提交。

**私有成员**

| 字段 | C++ 类型 | 含义与约定 |
| --- | --- | --- |
| `m_state_mutex` | `std::shared_mutex` | 当前曲面实例的读写锁。 |
| `m_builder` | `const detail::SurfaceBuilder` | 负责构建参考域和候选状态的组件。 |
| `m_mapper` | `const detail::SurfaceMapper` | 负责曲面求值及基函数查询的组件。 |
| `m_reconstructor` | `const detail::SurfaceReconstructor` | 执行采样与重建的组件。 |
| `m_symmetry` | `const detail::SurfaceSymmetry` | 构造对称候选网格的组件。 |
| `m_state` | `detail::SurfaceState` | 由读写锁保护的当前曲面状态。 |

<details>
<summary>完整类声明</summary>

```cpp
class CPGEO final
{
public:
    explicit CPGEO(MeshView p_control_mesh, const SurfaceOptions &p_options = {});
    explicit CPGEO(TriangleMesh p_control_mesh, const SurfaceOptions &p_options = {}, SymmetryMap p_restored = {},
                   std::vector<Point3> p_reference = {});
    ~CPGEO() = default;
    CPGEO(const CPGEO &p_other) = delete;
    CPGEO &operator=(const CPGEO &p_other) = delete;
    [[nodiscard]] SurfaceSnapshot snapshot() const;
    void save(const std::filesystem::path &p_path) const;
    [[nodiscard]] static CPGEO load(const std::filesystem::path &p_path);
    [[nodiscard]] std::vector<std::uint8_t> save() const;
    [[nodiscard]] static CPGEO load(std::span<const std::uint8_t> p_data);
    [[nodiscard]] std::string export_html() const;
    void set_control_points(std::span<const Point3> p_control_points, bool p_force = false);
    [[nodiscard]] std::vector<Index> fixed_control_indices() const;
    [[nodiscard]] EvaluationResult evaluate_reference(
        std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] EvaluationResult evaluate_uv(
        std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] BasisValue basis_reference(
        std::span<const Point3> p_reference_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] BasisValue basis_uv(
        std::span<const Point2> p_uv_points,
        EvaluationOrder p_order = EvaluationOrder::position) const;
    [[nodiscard]] TriangleMesh sample_reference_mesh(const SamplingOptions &p_options = {},
                                                     std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
    [[nodiscard]] TriangleMesh sample_mesh(const SamplingOptions &p_options = {},
                                           std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
    [[nodiscard]] SplineFit fit_spline_patches(const FitOptions &p_options = {}) const;
    void export_step(const std::filesystem::path &p_path, const FitOptions &p_options = {}) const;
    void reconstruct(const ReconstructionOptions &p_options = {});
    [[nodiscard]] SymmetricMesh symmetry_preview(const SymmetryGroup &p_options) const;
    void symmetry_apply(const SymmetryGroup &p_options);

private:
    mutable std::shared_mutex m_state_mutex;
    const detail::SurfaceBuilder m_builder{};
    const detail::SurfaceMapper m_mapper{};
    const detail::SurfaceReconstructor m_reconstructor;
    const detail::SurfaceSymmetry m_symmetry{};
    detail::SurfaceState m_state;
};
```

</details>

<a id="surface-public"></a>

## 公有接口

| 成员函数 | 访问级别 | 用途 |
| --- | --- | --- |
| [`CPGEO`](#fn-cpgeo-surface-surface) | 公有（`public`） | 从闭合控制网格构建曲面与参考球参数化。 |
| [`~CPGEO`](#fn-cpgeo-surface-destruct-surface) | 公有（`public`） | 在当前实例的所有并发操作结束后释放其几何及组件。 |
| [`CPGEO（复制构造）`](#fn-cpgeo-surface-surface-copy) | 公有（`public`） | 复制构造已显式删除，每个曲面实例独占自己的状态与同步对象。 |
| [`operator=`](#fn-cpgeo-surface-operator-assign) | 公有（`public`） | 复制赋值已显式删除，外部拓扑变更采用新实例。 |
| [`snapshot`](#fn-cpgeo-surface-snapshot) | 公有（`public`） | 在同一版状态上取得几何和选项。 |
| [`save`、`load`](#model-io) | 公有（`public`） | 在文件或内存中保存与恢复完整模型。 |
| [`set_control_points`](#fn-cpgeo-surface-set-control-points) | 公有（`public`） | 按现有控制点顺序更新物理坐标，复用参考球参数化。 |
| [`fixed_control_indices`](#fixed-control-indices) | 公有 | 查询当前控制网格的固定点索引。 |
| [`evaluate_reference`](#fn-cpgeo-surface-evaluate-reference) | 公有（`public`） | 按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`evaluate_uv`](#fn-cpgeo-surface-evaluate-uv) | 公有（`public`） | 按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。 |
| [`basis_reference`](#fn-cpgeo-surface-basis-reference) | 公有（`public`） | 计算归一化权重与截至指定阶数的固定 UV 导数。 |
| [`basis_uv`](#fn-cpgeo-surface-basis-uv) | 公有（`public`） | 计算归一化权重与截至指定阶数的固定 UV 导数。 |
| [`sample_reference_mesh`](#fn-cpgeo-surface-sample-reference-mesh) | 公有（`public`） | 在参考球上调整种子密度并执行指定轮数的分片平滑。 |
| [`sample_mesh`](#fn-cpgeo-surface-sample-mesh) | 公有（`public`） | 把参考采样网格映射到物理空间。 |
| [`reconstruct`](#fn-cpgeo-surface-reconstruct) | 公有（`public`） | 按实例约束重建控制网格，同时发布固定点索引和群作用表。 |
| [`fit_spline_patches`](#fn-cpgeo-surface-fit-spline-patches) | 公有（`public`） | 在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。 |
| [`export_step`](#fn-cpgeo-surface-export-step) | 公有（`public`） | 一次调用完成双三次样条拟合、缝合和 STEP 实体写出。 |
| [`symmetry_preview`](#surface-symmetry-preview) | 公有 | 生成候选网格和对应表。 |
| [`symmetry_apply`](#surface-symmetry-apply) | 公有 | 一次发布网格、参考参数化和对应表。 |

### 构造与生命周期

<a id="fn-cpgeo-surface-surface"></a>

#### `CPGEO`

```cpp
explicit CPGEO(MeshView p_control_mesh, const SurfaceOptions &p_options = {});
```

**功能**　从闭合控制网格构建曲面与参考球参数化。曲面拥有构建后的几何。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_mesh` | 输入 | `MeshView` | 物理空间中闭合、亏格为零的控制网格。三角面索引引用网格顶点。 |
| `p_options` | 输入 | `const SurfaceOptions &` | 参考球节点的影响邻域大小、固定点与有限群生成元。 |

**返回值**　构造函数，结果为当前实例。


**所有权重载**

```cpp
explicit CPGEO(TriangleMesh p_control_mesh, const SurfaceOptions &p_options = {}, SymmetryMap p_restored = {},
               std::vector<Point3> p_reference = {});
```

接收已有坐标和半边拓扑的所有权，调用方通过 `std::move` 转移网格存储。`p_options` 给出影响邻域及约束。`p_restored` 可提供同一网格的存档轨道，经校验后沿用原编号。`p_reference` 可传入与控制点逐一对应的单位球节点，空数组表示由构建器生成参考参数化。

<a id="fn-cpgeo-surface-destruct-surface"></a>

#### `~CPGEO`

```cpp
~CPGEO() = default;
```

**功能**　在当前实例的所有并发操作结束后释放其几何及组件。先前返回的快照继续有效。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　析构函数。

<a id="fn-cpgeo-surface-surface-copy"></a>

#### `CPGEO（复制构造）`

```cpp
CPGEO(const CPGEO &p_other) = delete;
```

**功能**　复制构造已显式删除，每个曲面实例独占自己的状态与同步对象。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `const CPGEO &` | 复制操作的源曲面。 |

**返回值**　该声明标记为 `= delete`。

<a id="fn-cpgeo-surface-operator-assign"></a>

#### `operator=`

```cpp
CPGEO &operator=(const CPGEO &p_other) = delete;
```

**功能**　复制赋值已显式删除，外部拓扑变更采用新实例。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_other` | 输入 | `const CPGEO &` | 复制操作的源曲面。 |

**返回值**　该声明标记为 `= delete`。

<a id="model-io"></a>

### 模型读写

`save()` 持有共享读锁，将同一版曲面状态按下表顺序写入连续字节数组。`save(path)` 在读锁释放后将该数组写到目标目录中的临时文件，关闭文件后通过重命名提交结果。内存流和文件采用相同的小端二进制布局。

| 顺序 | 字段 | 存储类型 |
| --- | --- | --- |
| 1 | 文件标记 | 8 字节，十六进制 `43 50 47 45 4F 01 0D 0A` |
| 2 | 影响点数、对称映射中的固定前缀长度 | 两个 `uint64_t` |
| 3 | 对称间距、最小三角形角度、最大法向夹角、主区方向三个分量 | 六个 `double` |
| 4 | 控制点、三角面、单位球参考节点 | 依次为 `double[3]`、`int32_t[3]`、`double[3]` 数组 |
| 5 | 固定点索引、生成元、对应关系、群变换 | 依次为 `int32_t`、`double[12]`、`int32_t[3]`、`double[12]` 数组 |

第 4、5 组中的每个数组都以一个 `uint64_t` 行数开头，随后按行写入数据。两个仿射矩阵数组每行表示一个 $3\times4$ 变换。

`load(path)` 读取文件并调用 `load(bytes)`。内核核对文件标记、数组尺寸、参考节点数和末尾位置。对行宽为 $w$ 字节、剩余长度为 $B$ 字节的数组，读取行数 $n$ 满足 $n\leq\lfloor B/w\rfloor$ 后进行内存分配。曲面构造函数从三角面重建半边拓扑，恢复参考节点，计算支撑阈值，建立支撑域索引，并校验固定点与对称轨道。

### 快照与控制网格

<a id="fn-cpgeo-surface-snapshot"></a>

#### `snapshot`

```cpp
[[nodiscard]] SurfaceSnapshot snapshot() const;
```

**功能**　在同一版状态上取得几何和选项。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

**参数**　空参数列表。

**返回值**　`SurfaceSnapshot`。独立持有控制网格、参考域、选项和对称映射的快照。

<a id="fn-cpgeo-surface-set-control-points"></a>

#### `set_control_points`

```cpp
void set_control_points(std::span<const Point3> p_control_points, bool p_force = false);
```

**功能**　按现有控制点顺序更新物理坐标，复用参考球参数化。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_control_points` | 输入 | `std::span<const Point3>` | 新的物理控制点坐标 `[V,3]`，数量和索引顺序与当前网格一致。 |
| `p_force` | 输入 | `bool` | 默认值为 `false`。固定点坐标发生变化时抛出参数异常。取 `true` 时允许更新固定主点。 |

主点坐标经群作用生成全部副本。全部坐标和固定点通过检查后，实例一次提交更新。

<a id="fixed-control-indices"></a>

#### `fixed_control_indices`

返回当前网格的固定点编号副本。首次构造从 `SurfaceOptions::m_constraints` 读取源网格编号，对称复制把保留的固定主点与全部群像列入固定集合。每次重建同时发布控制网格、固定索引与轨道对应表。

### 曲面位置与导数

<a id="fn-cpgeo-surface-evaluate-reference"></a>

#### `evaluate_reference`

```cpp
[[nodiscard]] EvaluationResult evaluate_reference(
    std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按单位球坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 单位球查询点 `[N,3]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](types.md#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

**异常**　`std::invalid_argument`。参考球北极支持位置求值，选择一阶或二阶导数时触发此异常。

<a id="fn-cpgeo-surface-evaluate-uv"></a>

#### `evaluate_uv`

```cpp
[[nodiscard]] EvaluationResult evaluate_uv(
    std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　按固定 UV 坐标一次计算物理位置及截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的 UV 查询点 `[N,2]`。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认值为 `m_position`。 |

**返回值**　[`EvaluationResult`](types.md#type-evaluationresult)。包含位置及截至 `order` 的各阶导数。

### 稀疏基函数与导数

<a id="fn-cpgeo-surface-basis-reference"></a>

#### `basis_reference`

```cpp
[[nodiscard]] BasisValue basis_reference(
    std::span<const Point3> p_reference_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重与截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_reference_points` | 输入 | `std::span<const Point3>` | 参考球查询点 `[N,3]`，每个点为单位向量。零阶支持北极查询。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](types.md#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

**异常**　`std::invalid_argument`。在固定参数图的北极查询一阶或二阶导数。

<a id="fn-cpgeo-surface-basis-uv"></a>

#### `basis_uv`

```cpp
[[nodiscard]] BasisValue basis_uv(
    std::span<const Point2> p_uv_points,
    EvaluationOrder p_order = EvaluationOrder::position) const;
```

**功能**　计算归一化权重与截至指定阶数的固定 UV 导数。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_uv_points` | 输入 | `std::span<const Point2>` | 固定参数图上的查询点 `[N,2]`，分量依次为 u、v。 |
| `p_order` | 输入 | `EvaluationOrder` | 最高导数阶数，默认返回零阶权重。 |

**返回值**　[`BasisValue`](types.md#type-basisvalue)。每个查询点对应一行，`value`、`first`、`second` 按最高阶连续填充。

### 采样与重建

<a id="fn-cpgeo-surface-sample-reference-mesh"></a>

#### `sample_reference_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_reference_mesh(const SamplingOptions &p_options = {},
                                                 std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
```

**功能**　在参考球上调整种子密度并执行指定轮数的分片平滑。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`TriangleMesh`。拥有顶点和连接关系的参考球网格。前 `p_fixed_count` 个种子保留原坐标和索引。

<a id="fn-cpgeo-surface-sample-mesh"></a>

#### `sample_mesh`

```cpp
[[nodiscard]] TriangleMesh sample_mesh(const SamplingOptions &p_options = {},
                                       std::span<const Point3> p_initial_nodes = {}, std::size_t p_fixed_count = 0) const;
```

**功能**　把参考采样网格映射到物理空间。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const SamplingOptions &` | 物理目标边长与分片平滑轮数。 |
| `p_initial_nodes` | 输入 | `std::span<const Point3>` | 单位参考球上的有序种子。空视图表示采用曲面当前参考节点。 |
| `p_fixed_count` | 输入 | `std::size_t` | 种子序列中需要保留参考坐标和索引的前缀长度。 |

**返回值**　`TriangleMesh`。物理采样网格，相同输入产生与 `sample_reference_mesh` 相同的顶点顺序和连接关系。

<a id="fn-cpgeo-surface-reconstruct"></a>

#### `reconstruct`

```cpp
void reconstruct(const ReconstructionOptions &p_options = {});
```

**功能**　按实例约束重建控制网格，同时发布固定点索引和群作用表。

候选状态由 [`SurfaceReconstructor::reconstruct()`](surface_reconstructor.md#fn-cpgeo-detail-surfacereconstructor-reconstruct) 构建。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const ReconstructionOptions &` | 采样选项、物理控制点拟合开关及正则化权重。 |

**返回值**　`void`。通过 `fixed_control_indices()` 查询新编号。

### B 样条拟合与 STEP 实体导出

两个入口共用 [`SplineExporter`](spline_exporter.md) 的分区、插值和误差计算。源曲面在拟合期间由共享读锁保护。

<a id="fn-cpgeo-surface-fit-spline-patches"></a>

#### `fit_spline_patches`

```cpp
[[nodiscard]] SplineFit fit_spline_patches(const FitOptions &p_options = {}) const;
```

**功能**　在指定的采样位置公差内，以双三次 B 样条面片逼近曲面。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标节点数。 |

**返回值**　`SplineFit`。拟合面片、参数图以及位置误差与接缝误差统计。

<a id="fn-cpgeo-surface-export-step"></a>

#### `export_step`

```cpp
void export_step(const std::filesystem::path &p_path, const FitOptions &p_options = {}) const;
```

**功能**　拟合完成后释放曲面读锁，直接向写出器传递本次生成的面片序列。写出器按毫米解释物理坐标，缝合面片、构造实体并写入指定文件。

**所属类**　`cpgeo::CPGEO`。

**访问级别**　公有（`public`）。

| 参数 | 方向 | C++ 类型 | 说明 |
| --- | --- | --- | --- |
| `p_path` | 输入 | `const std::filesystem::path &` | STEP 目标路径。 |
| `p_options` | 输入 | `const FitOptions &` | 位置公差、单轴分段上限与每片目标参考节点数。 |

**返回值**　`void`。写出完成后替换目标文件并释放临时数据。

### 对称预览与提交

<a id="surface-symmetry-preview"></a>

#### `symmetry_preview`（公有）

```cpp
[[nodiscard]] SymmetricMesh symmetry_preview(const SymmetryGroup &p_options) const;
```

**功能**　以读锁生成独立的候选网格。`p_options` 为输入的有限群和固定点选项。返回值 `SymmetricMesh` 包含固定前缀、对应三元组与 3 × 4 仿射矩阵。

<a id="surface-symmetry-apply"></a>

#### `symmetry_apply`（公有）

```cpp
void symmetry_apply(const SymmetryGroup &p_options);
```

**功能**　以写锁构建并发布候选几何状态。`p_options` 与预览相同，返回类型为 `void`。已提交的网格和对应表可由 `snapshot()` 读取。
