# CPGEO 构建与 PyPI 发布

## 项目结构

```text
cpgeo/
├── pyproject.toml              # 包信息、依赖、平台构建与测试配置
├── setup.py                    # setuptools 与 CMake 的连接
├── CMakeLists.txt              # 静态 C++ 内核、可选 C 接口与 C SDK 安装
├── MANIFEST.in                 # 源码发行包内容
├── .github/workflows/release.yml
├── include/cpgeo.h             # 公共 C99 接口
├── tools/generate_bindings.py  # C99 头文件到 ctypes 绑定的生成入口
├── src/
│   ├── cpgeo.cpp               # C ABI 实现
│   ├── include/                # C++ 内核声明
│   └── kernel/                 # 对应的 C++ 实现
├── python/cpgeo/
│   ├── _bindings.py            # 从 cpgeo.h 生成的类型、枚举和函数签名
│   ├── _native.py              # 动态库加载、NumPy 数组、状态码与资源管理
│   ├── surface.py              # Python CPGEO 类
│   └── lib/                    # 当前平台的构建产物
├── tests/
│   ├── cpp/                    # C99 与 C++ 验收
│   ├── python/                 # Python 接口、数值和 STEP 验收
│   └── packaging/              # wheel 内容与安装验收
└── docs/
```

`pyproject.toml` 集中维护项目名称、版本、Python 范围、依赖及多平台配置。`setup.py` 负责调用 CMake，并向 wheel 交付动态库。CMake 负责 C++20 编译、OpenMP、目标架构与 C SDK 安装。Python 通过 ctypes 调用 `cpgeo.h` 对应的接口。

类专用类型和算法位于各 C++ 类的私有部分。`src/include/types/` 承载模块间交换的数据，`utils/` 承载跨模块复用的方法。

## Python 绑定生成

在 Linux 开发环境中，使用 GCC 的 C99 预处理器和 ctypesgen 读取 `include/cpgeo.h`，再用 Ruff 整理生成文件。两个 Python 工具的版本固定在 `tools/requirements-bindings.txt`。

```bash
python -m pip install -r tools/requirements-bindings.txt
python tools/generate_bindings.py
python tools/generate_bindings.py --check
```

头文件与生成的 `python/cpgeo/_bindings.py` 一同提交。源码发行任务检查生成结果，每个平台的验收任务用本机 C 编译器核对结构体大小与字段偏移。源码包和 wheel 都携带生成文件，安装依赖由 `pyproject.toml` 管理。`CPGEO_*_INIT` 聚合初始化宏用于 C 调用方，Python 的便捷参数由封装层提供。

## 发行物

| 发行物 | 内容与作用 |
| --- | --- |
| `cpgeo-<版本>.tar.gz` | Python 源码、C++ 源码、C 头文件、CMake 配置、测试和文档。安装过程在目标机器上编译。 |
| `cpgeo-<版本>-py3-none-<平台>.whl` | Python 封装、当前平台动态库及修复工具收集的运行库。安装过程直接使用二进制。 |

`py3` 表示 Python 3 封装，`none` 表示 Python ABI 独立，平台字段描述操作系统及架构。Python 支持范围由 `requires-python = ">=3.10"` 决定。ctypes 通过 C ABI 访问动态库，同一平台 wheel 可供多个受支持的 Python 版本使用。[cibuildwheel 的 ctypes wheel 支持](https://cibuildwheel.pypa.io/en/stable/changelog/#v280)

源码目录中的本地动态库仅供开发。wheel 中的 CPGEO 动态库由本次构建生成，源码包以源码和构建配置交付。

<a id="gmsh"></a>

## Gmsh 构建与运行

`pyproject.toml` 在构建依赖和运行依赖中采用相同的平台条件与版本。[Gmsh 4.15.2 的发行文件](https://pypi.org/project/gmsh/4.15.2/#files)覆盖本项目的 Linux x86-64、Windows x86-64 和 macOS Apple Silicon 目标。安装过程由 pip 分别解析 Python 构建环境与用户环境的 Gmsh 包。wheel 修复工具将 Gmsh 列为外部依赖，CPGEO 与 Python 的 `gmsh` 模块共享同一个动态库。Gmsh 的分发条款见[官方许可证](https://gmsh.info/LICENSE.txt)。

`setup.py` 将当前解释器路径传入 `Python3_EXECUTABLE`。CMake 通过 Python 包元数据定位 `include/gmshc.h` 与平台动态库，在 Windows 上同时定位导入库。单独运行 CMake 时可用 `-DPython3_EXECUTABLE=/path/to/python` 选择装有 Gmsh 的环境。Linux 上的 Gmsh 还依赖 GLU 和 X11 运行库，Ubuntu 可执行以下命令。

```sh
sudo apt-get install libglu1-mesa libxrender1 libxcursor1 libxext6 libxft2 libxinerama1
```

Linux AArch64 和 Windows ARM64 默认发布基础包，包含曲面操作、样条拟合和模型读写。启用 STEP 时，将 `GMSH_ROOT` 环境变量指向目标架构的 Gmsh 4.15 SDK 根目录，再从源码安装。CMake 优先读取显式指定的 SDK。下面以 Linux AArch64 的安装目录为例。

```sh
export GMSH_ROOT=/opt/gmsh-sdk
export LD_LIBRARY_PATH="$GMSH_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install .
```

直接编译 C++ 项目时可使用 `cmake -S . -B build/native -DGMSH_ROOT=/opt/gmsh-sdk`。运行程序时让动态库加载器能够定位 SDK 运行库。Windows 使用 `PATH`，Linux 使用系统库目录或 `LD_LIBRARY_PATH`。

## 本地安装

编译环境：Linux 使用 GCC 或 Clang，Windows 使用 Visual Studio 2022 的 C++ 桌面工具，macOS 使用 Xcode Command Line Tools。CMake 由 Python 隔离构建环境安装。

```bash
python -m pip install .
```

开发安装：

```bash
python -m pip install -e ".[test]"
python -m pytest tests/python -q
```

开发安装将当前平台动态库放入 `python/cpgeo/lib/`。C++ 修改后再次执行安装命令，CMake 完成增量编译。

| 平台 | CPGEO 动态库 |
| --- | --- |
| Linux | `cpgeo/lib/libcpgeo.so` |
| Windows | `cpgeo/lib/cpgeo.dll` |
| macOS | `cpgeo/lib/libcpgeo.dylib` |

`CPGEO_LIBRARY` 指定完整动态库路径，用于调试专门的 CMake 构建。默认加载位置为已安装包的 `lib/`。加载时校验 `cpgeo_abi_version()` 与绑定中的 `CPGEO_ABI_VERSION` 一致。当前 C ABI 版本为 2。

## 本地发行包

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
```

`python -m build` 先生成源码包，再从源码包构建本机 wheel。输出位于 `dist/`，CMake 临时文件位于构建工作目录的 `build/` 下。

```bash
python tests/packaging/check_wheel.py dist/*.whl
python -m pip install --force-reinstall --no-deps dist/cpgeo-<版本>-py3-none-<平台>.whl
python tests/packaging/check_install.py
```

安装验收检查包的来源、动态库位置、C ABI 版本，以及位置、一阶和二阶导数的原生调用。该验收使用普通 wheel 安装环境。

## 构建参数

| 参数 | 作用 |
| --- | --- |
| `CMAKE_BUILD_PARALLEL_LEVEL` | 编译线程数；默认上限为 8。该设置属于构建阶段。 |
| `CMAKE_ARGS` | 追加的 CMake 配置参数，例如 `-DCPGEO_ENABLE_OPENMP=OFF`。 |
| `CMAKE_GENERATOR` | CMake 生成器，例如 `Ninja` 或 Visual Studio 生成器。 |
| `CC`、`CXX` | C 与 C++ 编译器选择。 |
| `MACOSX_DEPLOYMENT_TARGET` | macOS 最低系统版本。发布矩阵使用 `15.0`。 |
| `ARCHFLAGS` | macOS 架构选择，例如 `-arch arm64`。 |
| `cpgeo.set_max_threads()` | 动态库运行阶段的计算线程上限。 |

Linux 与 macOS 示例：

```bash
CMAKE_BUILD_PARALLEL_LEVEL=4 python -m pip install -e .
CMAKE_ARGS="-DCPGEO_ENABLE_OPENMP=OFF" python -m pip install .
```

PowerShell 示例：

```powershell
$env:CMAKE_BUILD_PARALLEL_LEVEL = "4"
python -m pip install -e .
```

## GitHub 平台矩阵

| 系统与架构 | Runner | wheel 平台 | 运行库处理 |
| --- | --- | --- | --- |
| Linux x86-64 | `ubuntu-24.04` | `manylinux_2_28_x86_64` | manylinux 容器与 auditwheel |
| Linux AArch64 | `ubuntu-24.04-arm` | `manylinux_2_28_aarch64` | 原生 ARM Runner、manylinux 容器与 auditwheel |
| Windows x86-64 | `windows-2022` | `win_amd64` | MSVC 与 delvewheel |
| Windows ARM64 | `windows-11-arm` | `win_arm64` | 原生 ARM Runner、MSVC ARM64 与 delvewheel |
| macOS Apple Silicon | `macos-15` | `macosx_15_0_arm64` | Apple Clang、标准 C++ 线程与 delocate |

Linux 发布基线为 glibc 2.28。manylinux 构建镜像提供 C++20 编译环境。[C++ 标准与 manylinux 镜像](https://cibuildwheel.pypa.io/en/stable/cpp_standards/)

OpenMP 在构建环境可用时启用，其他环境沿用内核的线程与串行实现。macOS wheel 显式设置 `CPGEO_ENABLE_OPENMP=OFF`，采用标准 C++ 线程后端，与 PyTorch 同进程运行。发布基线为 macOS 15。Windows 的 DLL 依赖由 delvewheel 检查并收集，包初始化代码配置对应搜索路径。[delvewheel 运行库处理](https://github.com/adang1345/delvewheel#usage)

每个平台构建一个 Python ABI 独立的 wheel。Windows ARM64 使用 Python 3.12、3.14 安装及测试，其余平台使用 Python 3.10、3.12、3.14。Windows ARM64 的 Python 3.10 构建项按测试依赖的二进制支持范围排除。测试包含动态库加载和 Python 数值测试。支持 Gmsh 的 wheel 通过 C++ 和 Python 调用内核写出 STEP。Linux x86-64 原生测试任务额外使用 `cadquery-ocp` 独立回读实体。[cibuildwheel Windows ARM64 构建与原生测试](https://cibuildwheel.pypa.io/en/v4.3.0/platforms/#windows-arm64-builds)

## GitHub Actions 流程

工作流文件为 `.github/workflows/release.yml`。原生验收、可编辑安装及各平台 wheel 构建统一使用 Ninja 和 Release 配置，`CMAKE_BUILD_PARALLEL_LEVEL=4` 限制同时执行的构建任务数。Windows 任务先按 Runner 架构加载 MSVC 开发环境，由开发环境选择 x64 或 ARM64 目标。

1. **原生验收**：Linux、Windows x86-64、Windows ARM64、macOS 分别运行 C99/C++ 测试及 Python 开发安装测试。
2. **源码包**：检查版本号，生成源码发行包，执行元数据检查并保存 artifact。
3. **平台 wheel**：五个平台下载同一源码包，执行编译、依赖修复和安装测试。
4. **wheel 验收**：检查 `py3-none-<平台>` 标签、动态库格式及包内平台一致性，保存 artifact。
5. **发布任务**：各项验收通过后，由触发方式选择 PyPI、TestPyPI 或构建产物下载。

| 触发方式 | 结果 |
| --- | --- |
| `main`、`master` 分支提交与 Pull Request | 构建、验收与 artifacts。 |
| Actions 手动运行，`publish = build-only` | 构建、验收与 artifacts。 |
| Actions 手动运行，`publish = testpypi` | 验收后上传 TestPyPI。 |
| 推送 `v<版本>` 标签 | 验收后上传 PyPI。 |

wheel 从源码发行包构建，确保 PyPI 上的源码和二进制来自同一套输入。

## Trusted Publisher 配置

PyPI 项目管理页面的 **Publishing** 中添加 GitHub Actions publisher。新项目可从账号的 **Publishing** 页面创建 pending publisher。[PyPI Trusted Publisher 配置](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)

| 字段 | PyPI | TestPyPI |
| --- | --- | --- |
| Project name | `cpgeo` | `cpgeo` |
| Owner | 当前 GitHub 用户或组织 | 同左 |
| Repository | CPGEO 仓库名 | 同左 |
| Workflow filename | `release.yml` | `release.yml` |
| Environment | `pypi` | `testpypi` |

在 GitHub 仓库 **Settings → Environments** 中建立 `pypi` 和 `testpypi`，与 publisher 的 Environment 字段对应。工作流通过 `id-token: write` 获取短期发布凭据。[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)

## TestPyPI 验收

将代码推送到 GitHub 后，进入 **Actions → Build, test and publish → Run workflow**，选择分支和 `publish = testpypi`。

新建普通 Python 环境，将依赖安装自 PyPI，再将指定版本的 CPGEO 安装自 TestPyPI：

```bash
python -m pip install numpy
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps cpgeo==<版本>
python tests/packaging/check_install.py
```

## 正式版本发布

版本号集中维护在 `pyproject.toml` 的 `[project].version`。例如将下一个版本设为 `2.0.2`，完成代码提交后执行：

```bash
git push origin HEAD
git tag v2.0.2
git push origin v2.0.2
```

工作流核对标签 `v2.0.2` 与包版本 `2.0.2`，构建全部平台并上传通过验收的源码包和 wheel。每次发布使用新的版本号，工作流保留完整构建日志和 artifacts。

安装验收：

```bash
python -m pip install --upgrade cpgeo==2.0.2
python tests/packaging/check_install.py
```

## 手动上传

GitHub Actions artifacts 提供已修复、已测试的平台 wheel 和源码包。下载同一版本的发行物到空目录后，通过 API token 执行手动上传：

```bash
python -m twine check release-dist/*
python -m twine upload release-dist/*
```

twine 的用户名为 `__token__`，密码为对应 PyPI 项目的 API token。标准发布入口为上述 GitHub Trusted Publishing 流程。[PyPA 发布指南](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)

## C SDK 安装

```bash
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/native --config Release --parallel
cmake --install build/native --config Release --prefix ./build/install
```

C++ 项目可以通过 `add_subdirectory` 引入源码并链接静态内核 `cpgeo_kernel`。仅使用内核时可设置 `CPGEO_BUILD_CAPI=OFF`。Python 包和 C SDK 使用默认启用的 `cpgeo_capi` 动态库。

安装目录包含公共 `include/cpgeo.h`、动态库、Windows 导入库和 CMake 包配置。CMake 调用方通过 `find_package(cpgeo CONFIG REQUIRED)` 和目标 `CPGEO::capi` 使用该 SDK。
