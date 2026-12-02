# CPGEO 验收测试

[`cpp/`](cpp/) 存放 C++ 内核和 C99 接口的验收用例及几何夹具。[`python/`](python/) 存放 Python 绑定、独立样条求值和 STEP 往返测试。[`packaging/`](packaging/) 检查发行包内容、平台标签和已安装动态库。

在仓库根目录运行以下命令，通过 CMake 和 CTest 编译和执行 C/C++ 验收用例。

```sh
cmake -S tests -B build/acceptance -DCMAKE_BUILD_TYPE=Release
cmake --build build/acceptance --parallel
ctest --test-dir build/acceptance -L baseline --output-on-failure
ctest --test-dir build/acceptance --output-on-failure
```

普通构建编译并链接每组测试。CTest 直接启动对应的可执行文件，断言失败会打印文件、行号和表达式。全部组通过即满足本阶段标准。单独运行一组可用 `ctest --test-dir build/acceptance -R '^sampling$' --output-on-failure`。多配置生成器使用 `--config Release` 构建，使用 `-C Release` 运行 CTest。

在 VS Code 中单步调试时，使用 Debug 配置构建，在测试源码或内核实现中设置断点，然后在 Testing 面板中点击对应测试旁的“调试测试”。

| 测试组 | 验收条件 |
| --- | --- |
| `types`、`c99_defaults`、`mesh_fixture` | 空数据与非空数据的计数正确。C99 默认值和状态码符合 ABI。两种密度的收腰网格经径向投影后均为覆盖一次的闭合单位球。这三组与 `runtime`、`half_edge_mesh` 组成 `baseline`。 |
| `runtime` | C 与 C++ 接口跨线程共享上限，配置值 0 产生正数预算，指定值 1 和 4 分别用于对应调用。 |
| `half_edge_mesh` | 验证闭合一环、边界一环、孤立顶点、双边界环的方向、局部翻边后的面绕序及对偶半边。退化面、绕序冲突、非流形边和分离顶点扇触发参数异常。 |
| `cg` | 对已知解的正定方程验证解向量；一步迭代上限和零曲率分别返回对应停止原因及最后的有限解。 |
| `triangulation`、`projection` | 平面四边形选取 Delaunay 对角线，近共圆纬度环在十二种插入顺序下得到闭合有向球面网格。球面三角剖分及翻边保持闭合定向，开孔得到对应边界环。投影通过已知坐标、往返、一阶和二阶解析值、北极及空批次检查。 |
| `mesh_quality` | 正三角形及直角三角形的解析最小角和面代价；目标间距随模型缩放时评分保持一致；反折和高角度目标保持软代价；翻边以整网格独立累计确认统一能量下降，覆盖周边邻面贡献。 |
| `construction` | 对两种物理绕序，检查构建后的物理有向体积符号、参考球覆盖、逐点第八近邻半径。移动控制点保留参考域，替换为开口网格失败后保留原状态。 |
| `support_index` | 将加速查询与逐点弦长计算对照，检查控制点顺序、分割面、支撑球边界、集中节点、大半径和空结果。 |
| `mapping` | 物理位置与旧版权重公式的独立稠密计算一致。按最高阶返回从位置起的连续结果，高阶数组按需分配。参考球与 UV 查询一致，同一份 CSR 索引用于权重、一阶导和二阶导，按请求阶数验证各字段并还原物理位置和导数，中心差分校验各导数分量。 |
| `sampling` | 一轮分片平滑保留固定种子，参考网格的有向体积相对变化至多 5%。用轮次入口的连接关系分别计算平滑前后体积，以单独测量顶点移动的贡献。同一曲面在全局线程上限 1 和 4 下得到相同连接关系，顶点逐分量误差至多 `1e-9`。物理采样点与映射结果一致。 |
| `reconstruction` | 收腰曲面以两种物理绕序分别重建。三个乱序指定的固定控制点按输入顺序返回新索引，物理坐标逐值相等，物理有向体积符号保持，参考球面逐面正向且总立体角为 `4π`。 |
| `symmetry` | 镜面、旋转、双镜面加旋转及半转组合；预览、提交、固定对应、物理定向及整体翻边稳定性。 |
| `seam_network` | 内部近切面凹陷保留、删除条带连通、三/四/六臂组合对称的完整交口、闭合流形及并发确定性。 |
| `spline_fit` | 六个根面均有面片，节点区间严格递增，控制点阵尺寸正确且坐标有限，拟合器报告的最大采样误差满足指定公差。 |
| `c_abi` | 用 C99 调用版本查询、创建、更新、投影和销毁接口。错误点数返回参数错误并保留原几何；两个快照在曲面销毁后仍分别持有更新前后的数据。 |


## Python 绑定

```sh
python -m pip install -e ".[test,step]"
python -m pytest -q tests/python
```

测试覆盖 快照往返、句柄释放后的结果所有权、固定控制点、对称预览与提交，以及独立随机点上的 B 样条位置误差。安装 Python 的 `step` 可选依赖后验证 STEP 实体和写出失败后的目标文件完整性。

## 发行包验收

```bash
python -m build
python tests/packaging/check_wheel.py dist/*.whl
```

`check_wheel.py` 检查 Python ABI 独立的平台标签、动态库格式及平台一致性。普通 wheel 安装环境中运行 `python tests/packaging/check_install.py`，验证加载库来自安装包，并执行真实曲面及二阶导数查询。完整发布流程见[构建与 PyPI 发布](../docs/releasing.md)。

对称接缝的归档回归包括扭转驱动器首轮与第 11 步、弯曲内腔第 18 步、24 重组合对称，以及 workspace3T 重建后的外壁与 444 个固定端盖控制点。几何验收覆盖闭合关联数、源控制点、固定轨道、预览一致性和映射支撑。角度目标采用软质量分布验收；保留面及固定点采用精确编号与坐标验收。

## 对称性能对照

```bash
python tests/python/benchmark_symmetry.py --library /path/to/baseline/libcpgeo.so --output /tmp/cpgeo-before
python tests/python/benchmark_symmetry.py --library build/native/lib/libcpgeo.so --output /tmp/cpgeo-after
```

基准包含 workspace3T、弯曲内腔第 18 步、24 重组合对称及扭转驱动器归档。每个库在独立进程中加载，线程上限默认 2，`--threads` 指定对照线程数，计时覆盖对称提交及查询结果构造。输出目录保存 `timings.json` 和每个案例的控制点、三角形、对应表、变换表、固定点数量与参考节点。`--repeat 3 --cases workspace` 用于单例中位数对照。

半边拓扑编辑验收包含批量追加、面片替换、空腔重剖分、顶点重编号、整体绕序反转、边分裂与收缩，以及完成校验后的并行只读遍历。
