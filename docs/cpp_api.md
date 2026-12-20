# CPGEO C++20 接口

[入口头文件](../include/cpgeo.hpp) · [完整示例](../example/cpp/basic.cpp) · [接口测试](../tests/cpp_api/test_api.cpp) · [C API](api.md)

`cpgeo::api` 通过公开的 `cpgeo.h` 调用 CPGEO 动态库。封装全部位于头文件中，应用程序只需标准库、安装后的头文件和动态库。

## 构建与安装

在仓库根目录执行以下命令。保留默认开启的 `CPGEO_BUILD_CAPI`。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DCPGEO_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
cmake --build build/native --config Release --parallel
ctest --test-dir build/native -C Release -L cpp_api --output-on-failure
cmake --install build/native --config Release --prefix build/sdk
```

外部工程将 `CMAKE_PREFIX_PATH` 指向安装前缀 `build/sdk` 的绝对路径。运行时需让系统能找到 CPGEO 动态库。

```cmake
cmake_minimum_required(VERSION 3.20)
project(surface LANGUAGES CXX)
find_package(cpgeo CONFIG REQUIRED)
add_executable(surface main.cpp)
target_link_libraries(surface PRIVATE CPGEO::cpp)
```

`CPGEO::cpp` 传递 C++20 和 `CPGEO::capi`。源码子目录构建也可以使用这个目标。

## 曲面求值

以下 `main.cpp` 从八面体控制网构建曲面，在一个 UV 坐标处求位置及一阶导数。

```cpp
#include <cpgeo.hpp>
#include <iostream>

int main()
{
    using namespace cpgeo::api;
    const double vertices[] = {1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
    const Index triangles[] = {4, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 5, 1, 0, 5, 2, 1, 5, 3, 2, 5, 0, 3};
    CPGEO surface({vertices, triangles}, {3});
    const double uv[] = {0.2, 0.4};
    const auto result = surface.evaluate_uv(uv, EvaluationOrder::first);
    std::cout << result.m_positions[0] << ' ' << result.m_first[0] << '\n';
}
```

## 模型读写

文件和内存形式共用 `save` 与 `load`。以下示例中的 `surface` 是已构建的 `cpgeo::api::CPGEO` 实例。

```cpp
surface.save("surface.cpgeo");
auto restored = cpgeo::api::CPGEO::load("surface.cpgeo");
auto bytes = restored.save();
auto copy = cpgeo::api::CPGEO::load(bytes);
```

无参 `save()` 返回独立的 `std::vector<std::uint8_t>`。`load` 在调用期间借用输入字节，返回持有独立句柄的曲面。二进制布局见[内核模型读写](cpp_kernel/surface.md#model-io)。

## 模块与生命周期

| 头文件 | 功能 |
| --- | --- |
| `cpgeo/mesh.hpp` | 控制网视图、三角剖分和边优化 |
| `cpgeo/evaluation.hpp` | 坐标转换、求值结果和导数阶数 |
| `cpgeo/surface.hpp` | 曲面、快照、基函数、采样、重建与样条拟合 |
| `cpgeo/symmetry.hpp` | 镜面与旋转生成元、对称群及控制点映射 |
| `cpgeo/runtime.hpp` | 工作线程数量 |

- `CPGEO` 独占曲面句柄，可以移动。调用 `get()` 仅借用底层指针。
- `MeshView`、`SymmetryMapView` 和 `std::span` 借用输入。使用视图时需保留原数组。构造完成后曲面持有自身数据。
- `EvaluationResult` 持有位置与导数数组。快照、网格、基函数和样条拟合等结果通过 `->` 访问，离开作用域时自动释放。可以用 `CPGEO restored(surface.snapshot());` 创建独立曲面。
- 对称生成元和变换矩阵按行存放，每个 3 × 4 矩阵包含 12 个 `double`。
- C 接口返回错误时抛出 `cpgeo::api::Error`，通过 `status()` 读取原始状态码。
