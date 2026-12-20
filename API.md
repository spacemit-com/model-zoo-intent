# model-zoo-intent API

Python 包名为 `spacemit_intent`，C++ 公共头文件为 `spacemit_intent.h`。C++ 与 Python 使用同一套命名：`IntentConfig`、`IntentCapabilities`、`IntentEngine`。环境变量前缀为 `SPACEMIT_INTENT_*`。

## 配置

`SpacemiT::IntentConfig` / Python `IntentConfig`：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| engine | `laya` | 后端：`laya` 或 `kev`（构建时需启用 `INTENT_WITH_KEV=ON`） |
| model_dir | 空 | 显式目录，或 `SPACEMIT_INTENT_MODEL_DIR`，或对应后端的默认模型缓存目录；仅默认目录缺模型时自动下载（`SPACEMIT_INTENT_DOWNLOAD=0` 可关闭） |
| provider | `spacemit` | Laya 默认使用系统 EP；Laya 诊断可设 `cpu`。Kev 当前仅支持 `cpu`（由 llama-server/ggml 后端决定硬件执行） |
| num_threads | 8 | 1–8；Laya 时为 EP/ORT 线程配置。Kev 当前此项不配置 llama-server 线程数 |
| pad_multiple | 0 | Laya：0 关闭或设置 token padding 倍数；Kev 必须为 0 |
| server_path | 空 | Kev 的 llama-server 可执行文件路径；优先于 `SPACEMIT_INTENT_KEV_SERVER_PATH`，随后尝试模型目录同级和 PATH |
| startup_timeout_ms | 0 | Kev llama-server 启动等待时间；0 使用默认值 |
| request_timeout_ms | 0 | Kev 单次请求超时；0 使用默认值 |

C++ 使用 `IntentConfig::Preset("laya")`、`AvailablePresets()`；Python 对应 `preset("laya")`、`available_presets()`。构造引擎时加载模型并创建 session，后续调用复用；配置在构造时复制，不支持运行中修改。

```cpp
#include <spacemit_intent.h>

auto config = SpacemiT::IntentConfig::Preset("laya");
config.model_dir = "/home/user/.cache/models/intent/laya-multilingual-v1";
SpacemiT::IntentEngine engine(config);
std::string response_json = engine.Call(request_json);
```

```python
from spacemit_intent import IntentConfig, IntentEngine

config = IntentConfig.preset("laya")
engine = IntentEngine(config)
result = engine.call({
    "state": "用户说：向左转。",
    "questions": {"direction": {
        "type": "choice", "instructions": "用户要求哪个方向？",
        "criteria": {"left": "向左", "right": "向右"},
    }},
})
```

`Call` / `call_json` 输入输出 JSON 字符串；Python `call` 接受 dict 或字符串，返回 dict。`GetConfig()` / `get_config()` 返回解析后的配置，`GetRuntimeVersion()` / `get_runtime_version()` 返回实际后端运行时信息（Laya 为 ORT 版本；Kev 为 llama-server 的 version/build_info）。同一实例的请求由互斥锁串行执行，Python native 调用释放 GIL。跨实例/进程的板端资源调度由应用负责。

## 请求

`state` 为字符串、对象或数组；`questions` 为按插入顺序排列的对象。每道题有 `type`、字符串 `instructions`、以及相应的 `criteria`：

| type | criteria | 结果 |
| --- | --- | --- |
| choice | 有序 `{标签: 说明}` 对象或字符串数组 | choice 标签、probabilities |
| score | 有序评分说明数组 | score（下标的概率期望）、legend、probabilities |
| noul | 可选 `{false: 说明, true: 说明}` 对象 | noul（true 的概率） |

Laya 与 Kev 的响应字段遵循各自的模型契约：

- Laya 的每道答案包含 `confidence` 和 `action.act_probability`。
- Kev 不产生 `action` 字段。Kev 的 choice/score 答案包含 `confidence`；当前 llama-server `/v1/systemone` 的 noul 答案只包含 `noul`，不保证有 `confidence`。
- Kev score 最多支持 10 个等级；超过上限在 SDK 请求校验阶段拒绝。

下面是 **Laya** 响应示例：

限制沿用 Laya 导出前端：请求最多 65536 字节、1–8 道题、每题 2–64 个选项、每题最长 1024 tokens、总有效 tokens 不超过 4096；问题 ID 为 1–256 字节。选项文本、题目和 state 按模型固定规则截断；`<mask>` 被替换为空格，marker 由前端插入。JSON 重复键、无效 Unicode、非有限数、未知类型和越界请求会报错。

返回结构：

```json
{
  "model": "laya-rl-agent",
  "answers": {
    "direction": {
      "type": "choice", "choice": "left",
      "probabilities": {"left": 0.8, "right": 0.2},
      "confidence": 0.2781, "action": {"act_probability": 0.7}
    }
  },
  "usage": {"input_tokens": 42, "output_tokens": 0}
}
```

以上数值仅演示格式。`input_tokens` 是各题有效序列长度之和，不包含 batch padding。

配置/请求错误在 C++ 抛 `std::invalid_argument`，Python 为 `ValueError`；模型、运行时或输出契约失败报异常，不返回空成功结果。显式请求 SpaceMIT EP 时不会在初始化失败后静默改用纯 CPU session。

## ONNX 合约

输入顺序固定为 `input_ids` INT64 `[B,S]`、`attention_mask` INT64 `[B,S]`、`marker_pos` INT64 `[B,O]`、`marker_mask` BOOL `[B,O]`、`qtype` INT64 `[B]`。输出为 `logits` FLOAT `[B,O]`、`act_logits` FLOAT `[B,2]`。初始化检查名称、类型、rank；每次运行检查输出 shape 和有效选项的有限值。
