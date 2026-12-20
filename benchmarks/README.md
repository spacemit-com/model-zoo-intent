# Intent 性能基准

## k3-pico 实测基线

在同一块 K3 测试板上采集。环境为 RISC-V Linux `6.18.3-generic`、Python `3.14.4`。
Laya 使用 ORT `1.24.2+spacemit.a1`、SpaceMIT EP `2.0.8+20261201` 和 8 线程；Kev 使用
`llama-server b12274-98fa194d2`，加载 `ggml-spacemit`，沿用服务端默认线程配置。

| 后端 | QPS（轮间中位数） | P50（ms） | P95（ms） | 基线失败数 | 独立复核 QPS / P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Laya | 4.707 | 214.838 | 222.868 | 0/300 | 4.717 / 222.560 |
| Kev | 0.761 | 1313.634 | 1316.625 | 0/300 | 0.760 / 1319.875 |

报告中的主机名以固定摘要代替，用于核对不同轮次的运行环境。原生扩展仅记录文件名和 SHA-256。

报告在 [k3-pico](k3-pico/) 中，包含每轮 `run_id`、源码归档 SHA-256、实际加载的原生扩展指纹、
模型与运行库指纹及逐请求延迟。源码标识和扩展指纹用于追溯，允许候选版本与基线版本不同。
Laya 在 SpaceMiT EP 模式下还记录引擎初始化后进程中的 `SPACEMIT_EP_*` 环境变量；这些值必须一致才可比较。
缺少该记录的旧 Laya EP 报告需要重采；可选的 `spacemit_ep.json` 仅在存在时纳入模型指纹。
两组基线的 QPS 和 P95 轮间极差均低于各自中位数的 0.5%；默认阈值暂保留为 10% 和 15%，
不以同一时段的三轮数据推定长期波动。本次只采集了中等长度、单客户端场景，未运行 Torch 准确率对比，
也未采集 K1 数据。

在空闲的 k3-pico 板卡上运行。先准备已校验的 Laya 模型目录和只含一个 Kev Q8_0 GGUF 的目录，再用支持 `/v1/systemone` 的 `llama-server` 运行：

```bash
bash tools/verify_remote.sh "$LAYA_MODEL_DIR" "$KEV_MODEL_DIR" /usr/bin/llama-server "$(git rev-parse HEAD)"
```

脚本在新的临时目录构建 EP 和 Kev 双后端，运行离线契约与真实模型集成测试，然后分别执行冒烟、三轮基线采样和一轮独立复核。脚本保留报告及日志，不修改已有构建目录，不自动下载模型。运行时正确性检查不是准确率评估；Laya 的 Torch 对比需要与模型版本匹配的参考输出。

每轮使用新建的单引擎、固定的 `intent-mixed-v1` 请求集，每请求五道题。首次请求和五次预热不计入其后的 100 次计时。QPS 按成功请求数除以计时段墙钟时间；P50 取中位数，P95/P99 采用最近秩。客户端并发不等于引擎并行：同一实例的调用由 SDK 串行执行。RSS 是 SDK 进程的前后快照，不包含 Kev 子进程，不用于回归判定。Kev 采用 `llama-server` 默认线程配置；报告记录实际启动参数和动态库身份。

## 比较基线

```bash
python3 tools/check_regression.py \
  --baseline benchmarks/k3-pico/laya-1.json \
  --baseline benchmarks/k3-pico/laya-2.json \
  --baseline benchmarks/k3-pico/laya-3.json \
  --current /path/to/laya-verify.json
```

Kev 将示例中的 `laya` 换成 `kev`。三轮基线按各指标的轮间中位数比较，不选最快的一轮。
默认 QPS 下降超过 10%、P95 增加超过 15% 或任一计时请求失败，均返回 `1`；通过返回 `0`。
Kev 报告必须记录服务端启动参数及动态库指纹；静态链接的推理库允许对应的指纹映射为空。
结果为空、字段缺失、样本不完整、`run_id` 重复或板卡、运行时、模型、请求集及场景配置不匹配时返回 `2`，不视为通过。
阈值可用 `--qps-threshold` 和 `--latency-threshold` 覆盖。K1 应单独采样，不能沿用 K3 基线；当前未启用自动性能门禁。
