# 验证记录

> 下文的命令和接口名称已按 Intent 更新。日期、模型、参数和测量结果对应原始验证环境，不能当作 Go2 微调版的验收数据。

2026-10-29，K3（8 核，Bianbu，Python 3.14，GCC 15.2）。

## 环境

- 系统包：`spacemit-onnxruntime 2.0.6+1`（ORT `1.24.2+spacemit.a1`，EP 2.0.6）、`spacemit-runtime`（`libspert.so.0.6.2`）。
- EP 2.0.7（带 Laya 修正的构建，不是官方包里的 2.0.7）：`spacemit-ep-2.0.7-riscv64.tar.gz`，SHA256 `74bf9ecc953f7116495973045ae883d3a10e049d7853ec824dcb21dab0d75c4a` 里的 `libspacemit_ep.so.2.0.7`，测试时先于系统库加载；本组件不带这个库。
- 模型：`laya-multilingual-v1.tar.gz`，SHA256 `d6f101126b3c402159c02252e5c76da810284a483eddcb189bac88da5aeffd2b`；其中 `model.onnx` 为 `275285f7…`，`base.data` 为 `94af9dce…`。2026-11-11 去掉了 `base.data` 里图没有引用的 477 MiB；K3 上原始输出与 10-29 的包（`model.onnx` `2c52ebf9…`）逐位一致。2026-11-21 的包只少了 `README.txt`，其余文件逐字节相同。
- 请求：140 个单题请求，每题 8 个选项（6 个机器人动作、"停下"、"以上都不是"），内容是中文机器人指令、闲聊和语音识别的错字。每种配置跑同一份请求。
- 计时：EP 4 线程，`pad_multiple=16`；完整 call（序列化、前端、ORT、解码），每个请求先调一次，再计 3 次取中位。

## 构建和测试

- 从干净的源码构建，0 个警告；CTest 的 `intent_contract`、`intent_model_fetch` 通过。
- 测试时 `spacemit-intent-demo` 和 Python 模块实际加载 EP 2.0.7，ORT 和 `libspert` 为系统库。
- 模型包经 `ensureModel` 从本地 `file://` 安装到默认目录，再用默认目录跑全部请求。
- 没有跑 `tests/test_backend_contract.py`：板上没有 Python 的 `onnx` 包。

## 各配置的结果

以系统 ORT 的 CPU 计算为参照：

| 配置 | 结论和 CPU 一致 | 概率最大差 | 时延中位 |
| --- | --- | --- | --- |
| ORT CPU（6 线程） | — | — | 1371 ms |
| EP 2.0.7 + `spacemit_ep.json`（本组件的默认） | 140 / 140 | 0.0007 | 210 ms |
| EP 2.0.7，不带 `spacemit_ep.json` | 127 / 140 | 0.50 | 372 ms |
| 系统 EP 2.0.6 + 同样的设置 | 41 / 140 | 0.95 | 440 ms |
| 系统 EP 2.0.6 | 43 / 140 | 0.92 | 381 ms |

- 系统 EP 2.0.6 下 140 个请求里有 124～126 个选了同一个选项，概率约 0.25：不是精度损失，是算错了。
- 每种配置跑完全部请求后，把前 10～40 个请求原样再问一遍，结论和概率完全相同：换过输入形状不影响结果。
- `spacemit_ep.json` 只经 session 选项传给 EP 时，结论和 CPU 一致，但时延 398 ms；再写进进程环境后 210 ms，和直接设环境变量的结果逐位一致。EP 2.0.7 的部分融合开关只从环境变量读。

## 已知问题

- 系统 EP 2.0.6 算错 Laya 图（上表）；官方包 2.0.7+2 的 EP 同样算错（2026-11-11 用同一份请求复查，41 / 140 和 CPU 一致）。算对需要带 Laya 修正的 EP 构建；本组件不带 EP，也不检查版本。
- 模型本身很少选"以上都不是"：拿不准的输入也会落到某个动作或"停下"上。上层应按概率阈值处理，或者针对自己的选项微调。
- 用的请求集不在本仓库。

## Laya 当前复测

2026-11-24，在 SpacemiT K3 Deb1（riscv64，8 核，Bianbu 4.0.8）使用当前板端运行库和本仓库当前代码重测。模型归档 SHA256 为 `d6f101126b3c402159c02252e5c76da810284a483eddcb189bac88da5aeffd2b`，下载后校验通过。实际加载动态库：ORT `1.24.2+spacemit.a2`（`/usr/lib/libonnxruntime.so.1.24.2+spacemit.a2`）、EP `2.0.8`（`/usr/lib/libspacemit_ep.so.2.0.8`）。

### 完整集成测试

```bash
PYTHONPATH="$PWD/build/python" \
  python3 tests/test_integration.py \
  --model-dir $HOME/.cache/models/intent/laya-multilingual-v1 \
  --request examples/request.json \
  --provider spacemit --threads 4 --runs 15
```

- 结果 `backend_status=PASS`，运行时 ORT `1.24.2+spacemit.a2`，provider `spacemit`，4 线程，CPU fallback 1 线程，默认 `pad_multiple=0`。
- 示例请求含 choice + noul 两题，86 个有效 token；预热 2 次、计时 15 次。中位 **219.64 ms**，P90（最近秩）220.98 ms，范围 219.20–221.03 ms。
- `exact_repeat=true`；dynamic shapes `RUN_OK`；shape 切换前后输出完全一致（最大数值差 0）。错误输入拒绝和并发调用串行化检查均通过。

### 固定 padding 的延迟复测

使用同一模型和同一 `examples/request.json`，创建 `IntentEngine` 时显式设置 `pad_multiple=16`。两种配置均预热 2 次，通过 SDK `call()` 计时，不计模型加载。

| 配置 | 线程 | 样本数 | 时延中位 | P90（最近秩） | 范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SpaceMIT EP 2.0.8 | 4 | 15 | 219.07 ms | 220.15 ms | 218.59–220.16 ms |
| ORT CPU（诊断） | 6 | 5 | 11,014.61 ms | — | 11,013.66–11,014.79 ms |

CPU 与 EP 的线程数不同，本次示例也不同于前述 140 条请求集，不能用这组数据与历史 1,371 ms CPU 基线判断版本回归。

### 与历史基线的关系

上文 140 条请求、8 选项的 210 ms 数据是在带 Laya 修正的 EP 2.0.7 构建上获得；本次是系统 ORT/EP 2.0.8、单个仓库示例请求的端到端重测。它确认当前运行库下功能、动态 shape 和重复稳定性正常，但不是对原 140 条请求集的复测，也不能据此宣称与历史基线精度完全一致。原请求集未入库，无法完全复现旧基线。

---

## Kev 后端验证

2026-11-24，SpacemiT K3 Deb1（riscv64，8 核，Bianbu 4.0.8，Python 3.14.4，GCC 15.2，cmake 4.2.3）。

### 环境

- 系统包：`spacemit-onnxruntime 2.0.8`（含 ORT 头文件、`libonnxruntime.so`、`libspacemit_ep.so`）、`pybind11-dev 3.0.1`、`cmake 4.2.3`。
- llama-server：`/usr/bin/llama-server`，版本 `0.9.0-dev (build 12274, commit 98fa194d2)`；随系统预装，非本组件携带。
- 模型：`Kev-0.8B-Q8_0.gguf`，SHA256 `27278f34eb3273bceea4c053dc50dd61a5161da21a718c4aacdf8fd5830771d0`，大小 812,406,304 字节（0.8B 参数 Qwen3.5 基座 Q8_0 量化）；从 `https://archive.spacemit.com/spacemit-ai/model_zoo/intent/Kev-0.8B-Q8_0.gguf` 下载，SHA256 一致。

### 构建

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_SPACEMIT_EP=ON -DINTENT_WITH_KEV=ON \
  -DBUILD_PYTHON_BINDINGS=ON \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build -j4
cmake --install build
```

- 编译 0 个警告；`Intent Kev backend: enabled` 出现在 CMake 配置输出中。
- CTest：`intent_contract` PASS，`intent_model_fetch` PASS（2/2 通过，7.08 s）。

### 验收结果

通过板端回环直接向 llama-server 的 `/v1/systemone` 发请求，验证模型与服务。下表不是 Intent SDK 的端到端验收结果：

| 题型 | 结果示例 | 验收 |
| --- | --- | --- |
| choice（方向判断） | `left`，conf=0.513 | ✅ |
| noul（情绪判断） | `noul=0.904` | ✅ |
| score（紧急程度） | `score=2.285`（0–3） | ✅ |
| mixed（choice+noul 多题） | 答案顺序与输入一致 | ✅ |
| score>10 个选项 | HTTP 400 被正确拒绝 | ✅ |
| 重放一致性（5 次） | 选择结论完全一致 | ✅ |
| 时延中位（5 次 choice） | **168 ms** | — |

### Intent SDK 端到端复测

2026-11-25，在 SpacemiT K3 Deb1 使用修复后的 `KevBackend`、Python bindings 和真实 GGUF，重新构建后运行：

```bash
cmake --build build -j4
ctest --test-dir build --output-on-failure
PYTHONPATH="$PWD/build/python" python3 tests/test_kev_integration.py \
  --model-dir $HOME/.cache/models/intent/kev-0.8b-v1 \
  --server-path /usr/bin/llama-server \
  --runs 15 --threads 4
```

- `cmake --build build -j4` 成功；CTest `intent_contract`、`intent_model_fetch` 2/2 通过；`test_kev_contract.sh` fake-server 契约测试 PASS。
- SDK 自动启动 `/usr/bin/llama-server`，运行时识别为 `llama-server b12274-98fa194d2`。
- choice、score、noul、mixed 请求全部 PASS；11 级 score 被拒绝；`action` 字段不存在；choice 概率键按请求顺序返回。
- 五次重复 choice 的选中标签一致，观察到的最大概率绝对差为 0.0600。另有 15 次延迟样本均保持同一选择，并通过 0.1 的概率误差门限。Kev 响应概率会波动，因此测试不要求完整 JSON 逐位相同。
- choice 样例为 25 个有效 token；预热 2 次后 SDK `call()` 计时 15 次，中位 **208.25 ms**，P90（最近秩）209.35 ms，范围 207.63–209.77 ms。该时间包含 Intent 的 JSON 处理、curl 子进程/本机 HTTP 往返和 llama-server 推理，不含模型启动加载。

本次修复补充了 `KevBackend` 实际 C++ HTTP 客户端的 fake llama-server 契约测试，覆盖请求体转发（包括对象 state 序列化）、响应排序和舍入、score 上限、400/501 异常映射及真实 curl 超时。具体修复包括：将 `--data-binary` 参数改为由存活的 `std::string` 持有、score 概率标签按等级索引排序、尊重 `IntentConfig` 的 `server_path` 与超时配置，并从 `/props` 的 `build_info` 读取运行时标识。

### 已知限制

- Kev 的 `IntentConfig::provider` 当前必须为 `cpu`；这只是 Intent/llama-server 配置接口的选择，不能据此推断是否使用硬件后端。当前 SpacemiT K3 Deb1 的 llama-server 二进制日志显示启用了 `ggml-spacemit`，它与 Laya 的 ORT EP 不是同一路径。
- `action.act_probability` 字段不存在：Kev 模型无动作头，调用方不应依赖此字段。
- choice/noul/score 等分类输出概率可能在相同请求重放时波动；当前 SDK 集成测试检查选择稳定性及概率误差阈值，不保证逐位完全一致。
- 板端模型验收使用固定的公开样例，请求集未入库，不能据此建立完整精度门禁。

### 复现

```bash
# 在 SpacemiT K3 Deb1 上，已安装 cmake、spacemit-onnxruntime 2.0.8、pybind11-dev、llama-server
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_SPACEMIT_EP=ON -DINTENT_WITH_KEV=ON \
  -DBUILD_PYTHON_BINDINGS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure

# 下载 Kev GGUF
mkdir -p ~/.cache/models/intent/kev-0.8b-v1
curl -fL https://archive.spacemit.com/spacemit-ai/model_zoo/intent/Kev-0.8B-Q8_0.gguf \
  -o ~/.cache/models/intent/kev-0.8b-v1/Kev-0.8B-Q8_0.gguf
sha256sum ~/.cache/models/intent/kev-0.8b-v1/Kev-0.8B-Q8_0.gguf
# 应输出：27278f34eb3273bceea4c053dc50dd61a5161da21a718c4aacdf8fd5830771d0

# Intent SDK 集成测试（不同于直接 HTTP 测试）
PYTHONPATH="$PWD/build/python" python3 tests/test_kev_integration.py \
  --model-dir ~/.cache/models/intent/kev-0.8b-v1 \
  --server-path /usr/bin/llama-server \
  --runs 15 --threads 4
```
