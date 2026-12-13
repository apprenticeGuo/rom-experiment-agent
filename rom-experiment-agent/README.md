# ROM Experiment Agent

在固定实验预算内，让语言模型选择 POD 维数和核回归超参数，根据验证误差继续试验，最后选定配置进行独立测试。数值后端采用 POD + RBF Kernel Ridge Regression，保存每次工具调用、配置和测量结果。PPMD 和 LDSO 算法尚未接入。

## 运行

Python 3.10 及以上。在仓库根目录安装后，可以直接运行合成数据上的随机搜索基线。

```bash
python -m pip install -e .
python -m rom_agent --planner random --budget 6 --output results/demo
python -m unittest discover -s tests -v
```

本地模型使用 Qwen2.5-0.5B-Instruct。以下命令安装 CUDA 版 PyTorch，并下载实测使用的模型提交。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[local]"
python -m pip install "huggingface_hub[cli]==0.30.2"
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/qwen
python -m rom_agent --planner local --model-path models/qwen --device cuda --budget 6 --output results/local
```

模型下载后从本地目录加载。CPU 环境可安装 CPU 版 PyTorch，并使用 `--device cpu`。每次运行使用新的输出目录。

## 圆柱绕流数据

添加 `--data-dir data/cylinder` 可运行流场实验，省略时使用合成参数化场。流场文件需要自行提供。

```bash
python -m rom_agent --planner random --data-dir data/cylinder --budget 6 --output results/cylinder-random
python -m rom_agent --planner local --model-path models/qwen --data-dir data/cylinder --device cuda --budget 6 --output results/cylinder-local
```

加载器按以下目录结构读取每个参数下的 `circle-2d-drag_150.vtu`，使用 `Velocity` 第一分量，并核对节点顺序和网格拓扑。

- 训练目录为 `flow0.2e-4` 到 `flow9.1e-4`，步长 `0.1e-4`，共 90 个。
- 测试目录为 `flow 2.55e-4`、`flow 5.05e-4`、`flow 7.55e-4`、`flow 9.25e-4`、`flow 9.45e-4`、`flow 9.65e-4`、`flow 9.85e-4`、`flow 10.05e-4`。`flow` 后有一个空格。

训练参数排序后，每第五个样本用于验证，形成 72 个拟合样本和 18 个验证样本。POD 基和参数标准化在拟合集上学习。配置选定后，用全部 90 个样本重新拟合，再评估 8 个独立测试参数。指标为逐参数相对 L2 误差的平均值。

## 已有结果

圆柱绕流实验每个流场包含 3802 个节点，随机搜索与本地模型使用相同的 6 次试验预算和 36 种候选配置。

| 规划器 | 验证相对 L2 | 测试相对 L2 | 模型调用次数 |
| --- | ---: | ---: | ---: |
| 随机搜索，seed=42 | 2.688% | 4.944% | 0 |
| Qwen2.5-0.5B-Instruct，受约束解码 | 7.505% | 9.134% | 8 |

本次 Qwen 运行的误差高于随机搜索。这是单次对照，尚不足以估计规划器的总体收益或成功率。配置、逐参数误差和模型输出均已保存。[随机搜索报告](benchmarks/cylinder-baseline/report.md) · [Qwen 报告](benchmarks/cylinder-local/report.md) · [调用记录](benchmarks/cylinder-local/events.jsonl)

## 模型如何选择实验

本地模式固定经过三个阶段，先调用 `describe_data`，再完成预算内的 `run_trial`，最后调用 `finish`。当前阶段决定可用工具名，模型在有限参数候选中生成选择。

候选为 `rank ∈ {2,4,8,16}`、`alpha ∈ {1e-6,1e-3,0.1}`、`gamma ∈ {0.1,1,10}`。超过数据允许秩的配置和已完成配置会被排除，预算超过可用候选数量时提前报错。token trie 限定合法调用的后续 token，各分支由模型 logits 进行贪心选择。最终 `trial_id` 同样由模型从已完成试验中选择。

每个响应最多执行一次工具调用。成功的不同配置计入 `--budget`，重复配置复用已有结果，`--max-turns` 限制模型调用次数。数值工具生成最终报告，测试集在选定配置后评估。

## API 模式

可连接兼容 Chat Completions `tool_calls` 的服务。设置 `ROM_AGENT_BASE_URL`、`ROM_AGENT_MODEL`，以及服务需要时的 `ROM_AGENT_API_KEY` 后运行

```bash
python -m rom_agent --planner llm --budget 6 --max-turns 30 --output results/api
```

客户端在基址后追加 `/chat/completions`，基址应包含服务要求的 `/v1` 等前缀。也可用 `--base-url` 和 `--model` 传入地址与模型名称。API 模式沿用阶段约束，参数由服务返回。本地模式额外限定了上述候选集合，比较结果时需要核对搜索空间。API 客户端尚未接入在线服务实测。

## 输出与测试

| 文件 | 内容 |
| --- | --- |
| `events.jsonl` | 模型消息、工具返回和解码约束 |
| `session.json` | 数据摘要、试验配置、误差及最终选择 |
| `report.json`、`report.md` | 选定配置与测试结果 |
| `run_status.json` | 完成状态、模型来源和调用统计 |

CPU 测试覆盖预算、去重、数据隔离、最终评估冻结、阶段约束、协议解析和候选 trie。GitHub Actions 使用 Python 3.12 执行这些测试。

参数化场重构的研究背景见 PPMD 论文。本仓库的 POD + 核岭回归后端使用 scikit-learn 的 PCA 和 KernelRidge 实现。[PPMD 论文](https://arxiv.org/abs/2601.07278) · [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) · [KernelRidge](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html)

本地工具调用格式遵循 Qwen 模板，模型版本和权重哈希见实测记录。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [工具调用文档](https://qwen.readthedocs.io/en/latest/framework/function_call.html)
