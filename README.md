# model-zoo-intent — 意图决策 SDK

支持 Laya 和 Kev 两个决策后端的 SDK 组件。C++ 和 Python 使用同一套 `IntentEngine` 公共接口；支持请求解析、推理、结果解码和本地模型准备。

组件对外名称为 `model-zoo-intent`，SDK 名称为 `spacemit-intent`。C++ 接口为 `SpacemiT::IntentConfig` / `IntentCapabilities` / `IntentEngine`，公共头文件 `spacemit_intent.h`，CMake 目标 `SpacemiT::intent`，环境变量前缀 `SPACEMIT_INTENT_*`；Python 包为 `spacemit_intent`。

板端结果、时延和已知问题见 [验证记录](docs/validation.md)。

## 支持的模型

| 模型 | 参数 | 格式 | 后端 | 题型 |
| --- | --- | --- | --- | --- |
| laya-multilingual-v1 | ~110M (mmBERT-base A3W2) | ONNX | Laya (ORT + SpaceMIT EP) | choice / score / noul |
| laya-go2-pilot-q-v1 | Go2 指令微调 | ONNX | Laya (ORT + SpaceMIT EP) | choice / score / noul |
| Kev-0.8B-Q8_0 | 0.8B (Qwen3.5 Q8_0) | GGUF | Kev (llama-server + ggml-spacemit) | choice / score / noul |

通用 Laya 是 `IntentEngine()` 的默认模型。Go2 使用独立的微调发布包，不能按推理返回的模型名称区分两套权重。安装匹配当前 Python 和系统推理库的 wheel 后，先准备再加载。

```bash
python3 -m spacemit_intent.models
python3 -m spacemit_intent.models laya-go2-pilot-q-v1
python3 -m spacemit_intent.models laya-go2-pilot-q-v1 --offline
```

第二条命令首次执行会下载并校验，第三条只校验缓存。自有模型仍可通过 `model_dir` 加载。详见 [Python 接口](python/README.md)。

### 性能数据（SpacemiT K3 Deb1）

**Laya**：使用 [`examples/request.json`](examples/request.json)（choice + noul 两题、86 个有效 token），通过 SDK `call()` 计时，包含序列化、前端处理、推理和解码，不含模型加载。运行时为 ORT `1.24.2+spacemit.a2`，每组预热 2 次。

| 配置 | 线程 | `pad_multiple` | 时延中位 | P90 | 样本数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SpaceMIT EP 2.0.8，集成测试默认配置 | 4 | 0 | 219.6 ms | 221.0 ms | 15 |
| SpaceMIT EP 2.0.8，固定 padding 复测 | 4 | 16 | 219.1 ms | 220.1 ms | 15 |
| ORT CPU，诊断复测 | 6 | 16 | 11,014.6 ms | — | 5 |

Laya 集成测试通过；重复调用与输入形状切换后响应一致。本次测试使用仓库示例，并未复现[历史 140 条请求基线](docs/validation.md#各配置的结果)。

**Kev SDK 集成复测**：在 SpacemiT K3 Deb1 上通过 `IntentEngine.call()` 实际启动 llama-server 并测量，choice 请求 25 个有效 token，预热 2 次、计时 15 次；中位 **208.2 ms**，P90（最近秩）**209.4 ms**，范围 207.6–209.8 ms。llama-server build 为 `b12274-98fa194d2`。跨重复请求选择标签一致；概率值会小幅波动，因此 SDK 集成测试检查选择一致和概率变化阈值，不要求整份 JSON 完全相同。

**Kev 直接 HTTP 数据**：板端回环直接请求 llama-server 0.9.0-dev（build 12274，带 ggml-spacemit）的 `/v1/systemone`，不经过 SDK；各场景预热 3 次、计时 15 次。此表和上方 SDK 数据的接口、请求内容不同，不能直接比较。


| 场景 | tokens | 时延中位 | P90 |
| --- | --- | --- | --- |
| noul | 18 | 156 ms | 157 ms |
| choice（2 选项） | 19 | 168 ms | 169 ms |
| score（4 级） | 22 | 183 ms | 183 ms |
| choice（4 选项） | 37 | 279 ms | 279 ms |
| mixed（choice + noul） | 63 | 449 ms | 451 ms |

Kev 无动作头，响应不包含 `action.act_probability`。

## 依赖与构建

K1/K3 系统依赖：`spacemit-onnxruntime`（包含 C++ ORT/EP 头文件与动态库）、`pybind11-dev`、`python3-dev`、CMake 和 C++17 编译器。无需编译 ORT、EP 或 spine-kernel。Python API 是本组件的 pybind11 绑定，不依赖 Python `onnxruntime` wheel。

在 K3 SDK 中构建并安装到 SDK staging：

```bash
# 在 Robotics SDK 根目录执行
source build/envsetup.sh
lunch k3-com260-unitree-go2-agent
cd components/model_zoo/intent
mm
```

K1 同样支持该原生构建入口，但运行时须显式设置 `num_threads=4`，demo 与真实模型测试使用 `--threads 4`，由系统 EP 调度，无需手动绑核。配置默认值 8 对应原 K3 验证条件，不适用于 K1。

也可以独立构建；CMake 会打印实际选择的系统库路径：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build -j4
ctest --test-dir build --output-on-failure
cmake --install build
```

默认 `USE_SPACEMIT_EP=ON`、`BUILD_PYTHON_BINDINGS=ON`。请求 EP 而依赖不存在时构建失败；运行时 EP 初始化失败也直接报错。CPU 诊断构建需显式 `-DUSE_SPACEMIT_EP=OFF`，并在运行时设置 `provider="cpu"`。不支持 EP 的算子仍由系统 ORT 正常分配到 CPU。

### Python wheel

Robotics 的 Go2 Agent 目标通过 CMake 构建 Laya 专用 wheel，保留通用版和 Go2 微调版两个模型条目，默认设置为 `INTENT_WITH_KEV=OFF`。Go2 配置显式选择微调版。独立发布的双后端 wheel 走下面的 Python 构建流程，默认启用 Kev，发布前还要进行 Kev 推理验证。两种构建可能得到同名 wheel，请分目录保存。

wheel 按目标板的 Python ABI 和架构原生构建；例如在 K3 上生成 riscv64/Python 3.14 wheel。需要预装匹配的 `spacemit-onnxruntime`（含系统 ORT/EP 库）、`pybind11-dev`、`python3-dev`、CMake、setuptools、wheel 和 C++17 编译器。wheel 仅打包 `spacemit_intent`、pybind11 扩展，不包含模型、ORT/EP 动态库或 `llama-server`。

```bash
cd python
python3 -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
python3 -m pip install --no-deps dist/spacemit_intent-*.whl
```

在 Kev 完整构建的环境还须具备 `llama-server`。在没有 Python `pybind11` 模块但有系统 CMake package 时，CMake 会直接查找 `pybind11-dev`；也可设置 `pybind11_DIR`。`USE_SPACEMIT_EP=OFF` 和 `INTENT_WITH_KEV=OFF` 可分别构建 CPU-only Laya 或省略 Kev。wheel 构建细节见 [`python/README.md`](python/README.md)。

### SpaceMIT EP 版本

本组件不带 EP，也不检查 EP 版本：链接和运行用的是系统安装的 `libspacemit_ep.so`。历史 140 请求精度基线是在带 Laya 修正的 EP 2.0.7 构建上得到；系统 EP 2.0.6 和官方 2.0.7+2 曾出现错误结果（见[验证记录](docs/validation.md)）。2026-11-24 又在系统 `spacemit-onnxruntime 2.0.8` 上通过了当前示例的 Laya 集成与动态 shape 重放测试；这不等于重跑了未入库的 140 请求精度基线。

## 模型

默认模型 `laya-multilingual-v1`：[Laya](https://huggingface.co/convaiinnovations/laya) 的 multilingual 版本（mmBERT-base 编码器），量化到 A3W2，没有重新训练；许可证为 Apache-2.0，来源和改动见包内的 `NOTICE`。

目录优先级为显式 `model_dir`、`SPACEMIT_INTENT_MODEL_DIR`、`$HOME/.cache/models/intent/laya-multilingual-v1`。只有最后这个默认目录缺文件时才自动下载：首次创建引擎时阻塞，包约 0.7 GB、解开 1.0 GB，安装完成前两者都在默认目录旁；设 `SPACEMIT_INTENT_DOWNLOAD=0` 关掉。需要 `curl`、`tar` 和 `sha256sum`（或 `shasum`）。手动下载：

```bash
mkdir -p ~/.cache/models/intent && cd ~/.cache/models/intent
wget https://archive.spacemit.com/spacemit-ai/model_zoo/intent/laya-multilingual-v1.tar.gz
echo "d6f101126b3c402159c02252e5c76da810284a483eddcb189bac88da5aeffd2b  laya-multilingual-v1.tar.gz" | sha256sum -c
tar -xzf laya-multilingual-v1.tar.gz && rm laya-multilingual-v1.tar.gz
```

自己的模型目录提供成套、匹配的导出文件：

```text
laya-multilingual-v1/
  model.onnx
  config.json
  tokenizer.json
  tokenizer-chars.bin
  tokenizer-merges.bin
  spacemit_ep.json      可选：这张图的 EP 设置
  ... ONNX 引用的外置权重文件（如有）
```

`tokenizer.json` 是 Laya 导出 bundle 的 BPE 元数据（包含 `chars`、`merges`、`byte_ids`、`added_tokens`），不是 Hugging Face 的原始 tokenizer 文件。本仓库不导出、不量化模型。FP32/INT8 都由传入的 ONNX 决定，不做隐式量化选择。模型文件不进入 Git。

需要离线消除形状依赖时，显式使用 [`tools/fold_shape_dependencies.py`](tools/README.md)。工具与其测试由本仓库维护，不属于 EP；转换后的模型须单独验证原始输出和性能。

EP 设置跟着模型走：`spacemit_ep.json` 里的算子名单、融合开关写的是这张图的节点名，只认 `SPACEMIT_EP_*` 键和字符串值。SDK 把它们传给 EP，也写进进程环境（已经设了的不覆盖），因为 EP 2.0.7 有些开关只从环境变量读；本组件自己不设算子名单或精度开关。线程配置参照 ASR：并行执行、EP `SPACEMIT_EP_INTRA_THREAD_NUM=8`，ORT CPU fallback 1 线程。Laya 在 EP 下开启 ORT 图优化 ALL 会报 `graph is not acyclic`，因此 EP 模式保留导出的原图（`ORT_DISABLE_ALL`）；CPU 诊断模式仍启用 ALL。计算精度和算子行为随系统包版本变化，由系统运行时负责。

## 使用

```bash
./build/spacemit-intent-demo --request examples/request.json
PYTHONPATH="$PWD/build/python${PYTHONPATH:+:$PYTHONPATH}" \
  python3 python/examples/intent_demo.py --request examples/request.json
```

demo 先空跑一次预热（EP 为这个输入形状做准备，约数秒，不计入），再连续调用 `--runs` 次（默认 20）报中位耗时。

独立安装的 Python 包位于 `<prefix>/<libdir>/pythonX.Y/site-packages`，可通过 `INTENT_PYTHON_INSTALL_DIR` 覆盖；把该目录加入 `PYTHONPATH`。SDK `mm` 安装后同样使用 staging 对应的目录。公共 C++ 头文件为 `spacemit_intent.h`，CMake 消费方式：

```cmake
find_package(spacemit-intent CONFIG REQUIRED)
target_link_libraries(your_app PRIVATE SpacemiT::intent)
```

详细配置、请求/结果字段见 [API.md](API.md)。`confidence` 与 `act_probability` 是模型统计输出；动作执行由上层应用决定。

## 性能测试

Laya 和 Kev 使用同一套 SDK benchmark，输出原始延迟样本和统计。模型加载、首次请求与稳态性能
分别计时；单引擎的并发客户端调用由 SDK 串行执行。运行方法、K3 基线和回归判定口径见
[性能测试说明](benchmarks/README.md)。性能任务手动运行或随发布验证执行，不作为 PR 门禁。

## 验证

无模型契约测试和模型下载测试（本地 `file://` 包，不联网；可在主机或 K3 运行）：

```bash
bash tests/test_contract.sh
bash tests/test_model_fetch.sh
```

如有原导出 bundle 的 `references.json`，额外验证 tokenizer、padding、marker 与参考精确一致，并用参考 logits 验证结果解码：

```bash
bash tests/test_contract.sh "$SPACEMIT_INTENT_MODEL_DIR" /path/to/references.json
```

K3 空闲时串行运行真实模型验收，包含所有问答类型、动态 shape、错误输入恢复、同一 session 重用和并发调用串行化；输出实际加载的动态库路径：

```bash
PYTHONPATH="$PWD/build/python${PYTHONPATH:+:$PYTHONPATH}" \
  python3 tests/test_integration.py --model-dir "$SPACEMIT_INTENT_MODEL_DIR" --request examples/request.json
```

K1 在上述命令末尾追加 `--threads 4`；C++ / Python demo 同样追加该参数。

这里的耗时是完整 `call`（解析、tokenizer、ORT、解码），不是纯网络时间。同形状重复请求检查结果一致性；切换 shape 后的数值变化通过 `exact_after_shape_change` 和 `shape_return_comparisons` 单独记录。上述契约与集成测试不包含原生 Torch 精度门槛。

组件运行 CI 项见 [`test.yaml`](test.yaml)。真正的 publisher pipeline 尚未确认；`test.yaml` 中出现 K3 integration scope 不代表真实发布流程已建立必需依赖。

安装测试依赖 `onnx` 后，可用微型图验证模型名称、dtype、输出 shape 和 NaN 错误路径（使用 CPU，不运行完整 Laya 网络）：

```bash
PYTHONPATH="$PWD/build/python${PYTHONPATH:+:$PYTHONPATH}" \
  python3 tests/test_backend_contract.py --model-dir "$SPACEMIT_INTENT_MODEL_DIR"
```

## 许可证

代码为 Apache-2.0（[LICENSE](LICENSE)）；`src/backends/laya/` 中的部分文件改编自 SpacemiT 的 Laya 示例（MIT），见 [NOTICE](NOTICE)。默认模型和下载的 EP 不在仓库里，各自的包内带许可证和说明。
