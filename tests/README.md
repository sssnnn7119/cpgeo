# CPGEO 验收测试

[`cpp/`](cpp/) 存放 C++ 内核和 C99 接口的验收用例及几何夹具。[`python/`](python/) 存放 Python 绑定、独立样条求值和 STEP 往返测试。[`packaging/`](packaging/) 检查发行包内容、平台标签和已安装动态库。

按照 [Gmsh 构建说明](../docs/releasing.md#gmsh)准备依赖。在仓库根目录运行以下命令，通过 CMake 和 CTest 编译和执行 C/C++ 验收用例。

```sh
cmake -S . -B build/tests -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/tests --parallel
ctest --test-dir build/tests -L baseline --output-on-failure
ctest --test-dir build/tests --output-on-failure
```

普通构建编译并链接每组测试。CTest 直接启动对应的可执行文件，断言失败会打印文件、行号和表达式。全部组通过即满足本阶段标准。单独运行一组可用 `ctest --test-dir build/tests -R '^sampling$' --output-on-failure`。多配置生成器使用 `--config Release` 构建，使用 `-C Release` 运行 CTest。

在 VS Code 中单步调试时，使用 Debug 配置构建，在测试源码或内核实现中设置断点，然后在 Testing 面板中点击对应测试旁的“调试测试”。

| 测试组 | 验收条件 |
| --- | --- |
| `types`、`c99_defaults`、`mesh_fixture` | 空数据与非空数据的计数正确。C99 默认值、状态码和线程上限的读写符合 ABI。两种密度的收腰网格经径向投影后均为覆盖一次的闭合单位球。这三组与 `runtime`、`half_edge_mesh` 组成 `baseline`。 |
| `runtime` | C++ 内核跨线程共享上限，配置值 0 产生正数预算，指定值 1 和 4 分别用于对应调用。 |
| `half_edge_mesh` | 验证闭合一环、边界一环、孤立顶点、双边界环的方向、局部翻边后的面绕序及对偶半边。退化面、绕序冲突、非流形边和分离顶点扇触发参数异常。 |
| `cg` | 对已知解的正定方程验证解向量；一步迭代上限和零曲率分别返回对应停止原因及最后的有限解。 |
| `triangulation`、`projection` | 平面四边形选取 Delaunay 对角线，近共圆纬度环在十二种插入顺序下得到闭合有向球面网格。球面三角剖分及翻边保持闭合定向，开孔得到对应边界环。投影通过已知坐标、往返、一阶和二阶解析值、北极及空批次检查。 |
| `mesh_quality` | 正三角形及直角三角形的解析最小角和面代价；目标间距随模型缩放时评分保持一致；反折和高角度目标保持软代价；翻边以整网格独立累计确认统一能量下降，覆盖周边邻面贡献。 |
| `construction` | 对两种物理绕序，检查构建后的物理有向体积符号、参考球覆盖、逐点第八近邻半径。移动控制点保留参考域，替换为开口网格失败后保留原状态。 |
| `support_index` | 将加速查询与逐点弦长计算对照，检查控制点顺序、分割面、支撑球边界、集中节点、大半径和空结果。 |
| `mapping` | 物理位置与旧版权重公式的独立稠密计算一致。按最高阶返回从位置起的连续结果，高阶数组按需分配。参考球与 UV 查询一致，同一份 CSR 索引用于权重、一阶导和二阶导，按请求阶数验证各字段并还原物理位置和导数，中心差分校验各导数分量。 |
| `sampling` | 一轮分片平滑保留固定种子，参考网格的有向体积相对变化至多 5%。用轮次入口的连接关系分别计算平滑前后体积，以单独测量顶点移动的贡献。同一曲面在全局线程上限 1 和 4 下得到相同连接关系，顶点逐分量误差至多 `1e-9`。物理采样点与映射结果一致。 |
| `reconstruction` | 收腰曲面以两种物理绕序分别重建。三个乱序指定的固定控制点按输入顺序返回新索引，物理坐标逐值相等，物理有向体积符号保持，参考球面逐面正向且总立体角为 `4π`。 |
| `extension_actuator` | 伸长驱动器 3 组内外壁检查点。控制网格检查闭合流形、正面积、参考球覆盖、有向体积符号、432 个外壁固定点和 12 重对称关系。重建前后的曲面采样网格另检查自交和内外壁相交。 |
| `symmetry` | 检查镜面、旋转、双镜面加旋转及半转组合的 3 × 4 仿射变换、预览、提交、固定对应、物理定向与网格闭合。 |
| `seam_network` | 内部近切面凹陷保留、删除条带连通、三/四/六臂组合对称的完整交口、闭合流形及并发确定性。 |
| `spline_fit` | 六个根面均有面片，节点区间严格递增，控制点阵尺寸正确且坐标有限，拟合器报告的最大采样误差满足指定公差。 |
| `c_abi` | 用 C99 调用版本查询、创建、更新、投影和销毁接口。错误点数返回参数错误并保留原几何；两个快照在曲面销毁后仍分别持有更新前后的数据。 |


## Python 绑定

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests/python
```

测试覆盖快照往返、句柄释放后的结果所有权、固定控制点、对称预览与提交，以及独立随机点上的 B 样条位置误差。对称曲面保存和加载后，`symmetry_generators` 和 `transforms` 中的每个矩阵均为 3 × 4。STEP 测试覆盖 Gmsh 会话恢复、壳体闭合性和文件替换。安装 `python -m pip install "cadquery-ocp>=7.8"` 后可额外使用独立读入器检查实体和面数。

### 归档模型回归

所有 `.cpgeo` 模型平铺在 [`tests/data/`](data/)。同目录的 [`models.json`](data/models.json) 记录文件名、测试函数及参数。`all_models` 指定公共检查，`models` 以文件名为键，每个条目按函数名列出专项配置。`{}` 表示仅执行公共检查。测试收集阶段核对文件、清单和函数名，重复登记、缺失文件或遗漏登记会触发错误。

| 测试函数 | 模型用途 | 主要参数 |
| --- | --- | --- |
| `test_archived_model` | 每份模型的基础几何检查 | 全部归档 |
| `test_reference_sphere` | 两种面绕序的参考球参数化 | `mean_limit` 和 `percentile_limit` 控制三角形形状指标 |
| `test_symmetry` | 镜面、旋转和组合对称 | `id` 为用例名，`group` 为生成元组合，数组表示同一模型的多组设置 |
| `test_reconstruction` | 曲面重建、固定点、法向及积分点 | `seed_size` 为目标边长，`iterations` 默认为 1 |
| `test_step_fit` | STEP 分片拟合 | `tolerance` 和 `max_spans` |
| `test_volume_mesh` | Gmsh 体剖分及 C++ 的 `extension_actuator` 回归 | 相同 `pair` 的两份模型分别指定 `wall` 为 `outer` 和 `cavity`，`rebuild` 控制体剖分前的重建 |

在仓库根目录运行 [`test_data.py`](python/test_data.py) 可以查看模型分工、执行逐文件检查或追加全部专项测试。

```sh
python tests/python/test_data.py --list
python tests/python/test_data.py
python tests/python/test_data.py --full
python tests/python/test_data.py --full -k step11_cavity
python tests/python/test_data.py --full -k test_reference_sphere
```

逐文件检查涵盖控制点有限性、网格闭合与连通性、顶点扇、参考球正向与单次覆盖，以及每个参考三角形球面中心处的基函数支撑、一阶与二阶导数、切向面积和平均曲率。带对称生成元的归档还检查控制点对应关系与变换矩阵。历史对照网格同样参与逐文件检查。

#### 伸长驱动器

模型清单的 `test_volume_mesh` 包含 3 组外壁和内腔检查点。文件名中的步号对应 `log/geometry/actuator/Surface-{0,1}_iter-*.cpgeo` 的存档编号。外壁为 `Surface-0`，内腔为 `Surface-1`。

| 原始算例 | 存档步 | 失败现场与验收路径 |
| --- | --- | --- |
| `01_extension_actuator_T20261228_221900` | 9 | 两壁直接采样，复查内腔采样自交和 Gmsh 体剖分。 |
| `01_extension_actuator_T20261228_170212` | 10 | 外壁重建，内腔直接采样，复查边面相交。C++ 另测内腔重建恢复后的两壁。 |
| 上述 `170212` 的 CPU 恢复重放 | 11 | 第 12 步完整重建，复查缝合处的额外闭壳、分离顶点扇和内腔相邻面法向夹角。 |

`extension_actuator` 对每份检查点执行直接采样、重建及重建后采样。目标边长为 1，采样平滑 2 轮，重建平滑 4 轮，匹配系数为 0.1。[`test_extension_meshing.py`](python/test_extension_meshing.py) 按表中路径提交两层离散三角网格，验证 Gmsh 生成的四面体数量为正。该组使用 Gmsh Python 包 4.15 及以上版本，缺少依赖的平台由 pytest 标记为跳过。

[第 12 步缝合前网格](data/extension_step12_before_stitch.cpgeo) 来自 `surface_1_step12/before_stitch.obj` 的 4931 个顶点和 9858 个三角形。单独施加双镜面与三重旋转，用于隔离缝合拓扑。历史坏网格的 6 个小闭壳与主体共用 12 个顶点，边的面数和欧拉示性数均正常。验收进一步检查每个顶点只有一个闭合扇，所有面经共享边连通。完整重建使用第 11 步原曲面求值器，拟合后按 `normal_percentile: 1` 检查内腔相邻面法向点积的第 1 百分位，要求其达到存档中 150° 夹角目标对应的余弦值。

```sh
ctest --test-dir build/tests -R '^extension_actuator$' --output-on-failure
python -m pytest -q tests/python -k extension
```

#### 其他归档模型

[弯曲内腔第 18 步的历史预期网格](data/bending_cavity_iteration18_symmetry_expected.cpgeo) 单独保存，供对照使用。对称缝合前的输入保存原始控制网格与固定点，生成元由测试用例提供。已完成缝合的检查点直接恢复参考节点、对称群和控制点对应关系。

`test_symmetry` 和 `test_reconstruction` 的模型按初始重建和已有网格的对称重建流程分组，检查网格闭合、主控制点来源、对称对应关系，以及归档指定的固定点。各组同时检查物理空间有向体积符号。专项回归如下。

| 模型 | 专项检查 |
| --- | --- |
| 扭转内腔 | 同一归档分别用 90° 和 150° 法向夹角目标检查新接缝。 |
| 扭转外壁首轮、第 11 步 | 两者都检查接缝角度和固定端盖，首轮额外检查三角形畸变和边长分布。 |
| 弯曲内腔第 18 步 | 双镜面对称的预览与提交一致，提交后的参考球查询有足够的支撑点和非退化导数。 |
| workspace 外壁、workspace 第 5 步外壁 | 镜面对称保留 444 个固定端盖控制点，并检查提交后的映射。第 5 步还检查预览与提交一致，覆盖上端盖和侧壁争用同一条边的回归。 |
| 3T 第 0 步初始外壳 | 从带轴向扰动的原始圆柱和固定端盖开始构建参考球，执行首次撒点、镜像缝合和拟合，检查网格闭合及 444 个固定点。 |
| 3T 外壁首轮 | 用归档生成参数复现首轮普通重建后的输入，检查跨镜面三角形的最小角、低分位角度、最长边与长高比，以及 444 个固定点。 |
| workspace 第 11 步外壁 | 重放下端盖与侧壁交界处回折的镜像边界，覆盖冲突路径扩展搜索，并检查闭合网格、444 个固定点及提交后的映射。 |
| workspace 第 16 步外壁 | 检查固定端盖完全复制主侧连接，444 个固定点覆盖其完整镜像轨道。 |
| workspace 内腔上端盖 | 检查镜面接缝两侧相邻三角形的法向，防止上沿翻折。 |
| 弯曲驱动器第 4 步外壁 | `BendingActuator_T20261215_150021` 的 150 mm 外壁，688 个固定端盖控制点。检查重建闭合、镜像对应、固定坐标及两端盖三角形绕序和总面积。覆盖映射坐标评价翻边后恢复固定坐标引起端盖重叠的回归。 |
| 24 重组合对称 | 在原始控制网格上施加两组镜面反射和六重旋转，检查固定点数量和坐标。 |
| 粗网格的 24 重组合对称重建 | MorphOpt CI 中双镜面与六重旋转组合的 seed 10 失败输入，192 个控制点、48 个固定点。连续重建两次，检查流形闭合、24 重对应关系、固定点坐标、三角形正面积、逐面基函数支撑及映射一阶导数。 |

`test_reference_sphere` 中的 3 份弯曲模型（稀疏内腔、内腔、外壁）及 workspace3T 第 21 步重建后的中间气腔共用参考球参数化测试。每份都用原始和反向面绕序检查球面覆盖、三角形质量、基函数支撑及曲率。同组的 [workspace3T 第 45 步中间气腔](data/workspace3t_step45_middle_cavity.cpgeo) 保存失效前的原始检查点。测试加载已存参考节点，以间距 1、4 轮平滑及匹配系数 0.1 重建，检查最大球面三角形面积，并逐面复算 MorphOpt 四等分后的 12 个曲率积分点。

弯曲外壁和内腔另用于 STEP 拟合回归，每轴最多 64 段，最大采样误差上限 0.01。该项使用现存弯曲模型复测 11 月 27 日的拟合参数。

在仓库根目录按组运行以下命令。

```sh
python -m pytest -q tests/python/test_symmetry_reconstruction.py
python -m pytest -q tests/python/test_reference_parameterization.py
```

粗网格重建回归读取 [coarse_combined_reconstruction.cpgeo](data/coarse_combined_reconstruction.cpgeo)。归档来自 MorphOpt 的 `test_cpgeo_replicates_primary_cap_with_axial_mirror_and_rotation`，保存失败前的完整 CPGEO 状态。重放参数为采样间距 0.9、4 轮平滑及匹配系数 0.1，测试直接调用 CPGEO。

`test_zipper_can_close_same_side_ears` 覆盖镜像边界上连续 1、2、3 个凹入顶点的补面。三点深凹口采用 2.25 的凹入深度，检查两侧补面连接一致、跨凹口弦两侧各有一个面，以及补面后的跨链连接。

运行 `test_symmetry_reconstruction.py` 后，每个测试实例的交互 HTML 位于 `build/symmetry-reconstruction/`，入口为 `index.html`。文件名包含测试名及参数名，连续重建按迭代编号保存。查看器显示参考球、物理控制网格和控制点映射，支持旋转、缩放及点选编号。预览结果以输出控制点和三角形建立展示曲面，参考参数化由展示曲面重新计算。

### 新增模型

将归档放入 `tests/data/`，在 `models.json` 的 `models` 中登记文件名与测试函数。下例将同一份弯曲内腔归档用于参考球和 STEP 拟合测试。

```json
{
  "bending_cavity_before_reconstruction.cpgeo": {
    "test_reference_sphere": {"mean_limit": 1.5, "percentile_limit": 2.0},
    "test_step_fit": {"tolerance": 0.01, "max_spans": 64}
  }
}
```

对称测试和性能对照共用 [生成元组合](python/symmetry_cases.py)。固定控制点索引来自归档。CMake 在配置阶段读取同一份清单，清单修改后由构建系统自动更新配对参数。

## 发行包验收

```bash
python -m build
python tests/packaging/check_wheel.py dist/*.whl
```

`check_wheel.py` 检查 Python ABI 独立的平台标签、动态库格式及平台一致性。普通 wheel 安装环境中运行 `python tests/packaging/check_install.py`，验证加载库来自安装包，并执行真实曲面及二阶导数查询。完整发布流程见[构建与 PyPI 发布](../docs/releasing.md)。

## 对称性能对照

```bash
python tests/python/benchmark_symmetry.py --library /path/to/baseline/libcpgeo.so --output /tmp/cpgeo-before
python tests/python/benchmark_symmetry.py --library build/native/lib/libcpgeo.so --output /tmp/cpgeo-after
```

基准包含 workspace3T、弯曲内腔第 18 步、24 重组合对称及扭转驱动器归档。每个库在独立进程中加载，线程上限默认 2，`--threads` 指定对照线程数，计时覆盖对称提交及查询结果构造。输出目录保存 `timings.json` 和每个案例提交后的 `.cpgeo` 模型。`--repeat 3 --cases workspace` 用于单例中位数对照。

半边拓扑编辑验收包含批量追加、面片替换、空腔重剖分、顶点重编号、整体绕序反转、边分裂与收缩，以及完成校验后的并行只读遍历。
