# Laya 离线形状整理工具

`tools/fold_shape_dependencies.py` 使用已知维度折叠小型 INT64 Shape→Gather 及后续整数表达式，并将可证明等价的 Reshape 参数改为常量。动态维度只有与输入同一位置的符号维度相同时才替换为 `0`（沿用输入维度），不固定 batch 或序列长度。它保留原有权重、量化参数与浮点运算节点；带 `allowzero=1`、共享/公开的 Reshape 参数以及无法证明的维度保持不变。整数除法只折叠非负被除数、正除数，溢出表达式保持运行时计算。当前只支持平面计算图，含控制流子图的模型会拒绝处理，以免误删被子图隐式引用的形状值。

离线改图会影响原有分区评分，可能让原本在 CPU 上的 Softmax、LayerNormalization 等转入 EP。仅保持权重和数学表达式不变，不能保证浮点结果相同。因此工具必须读取基线 ORT profile，并生成按节点名称保留 CPU 数值计算的环境配置；该配置须与派生模型一起使用。profile 应覆盖需要验证的分支，并与原始模型和运行库对应。工具输出仍是待验证候选，不能代替原始输出精度验收。

依赖 `onnx`、`numpy`；`--symbolic` 额外使用当前 Python ORT 的符号形状推导，关闭自动合并维度和猜测输出 rank。示例：

```bash
python3 tools/fold_shape_dependencies.py models/model.onnx \
    --output models/fused.onnx --baseline-profile baseline-ort.json --symbolic
source models/fused.shape.env
```

派生 ONNX 必须写在原始 ONNX 旁边，使外部权重引用保持不变；已有模型、报告和环境文件不会被覆盖。`fused.shape.json` 记录原始/派生模型与 profile 的 SHA256、改写节点以及必要的 CPU 节点过滤项；环境文件保留已有按名称过滤项。其余 EP 精度、线程、图融合和内存复用选项须沿用基线。系统库、应用 backend 和原始模型均不自动替换。

先验证代表性输入及长短 shape 往返的原始输出，再按固定线程数、请求和预热次数交叉测速。较少的 CPU 节点/EP 子图不等于更快：融合会改变布局、工作集和内存规划，长短请求可能得出不同结果。动态内存复用也须重新测量；全局关闭可能显著增加变长输入的内存占用。此工具及派生模型均为显式选择路径，不自动成为默认配置。

## 验证工具

```bash
python3 -m unittest discover -s tests -p test_shape_folding.py -v
```

此脚本只在显式调用时整理已有 ONNX；Intent backend 不自动运行它，也不增加 native 或 Python 绑定的运行时依赖。
