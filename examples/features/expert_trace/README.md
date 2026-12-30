# Qwen3 BF16 纯 Decode 专家路由采集

在单机上使用本分支的 vLLM 源码和匹配的 PyTorch、Triton、vLLM 扩展。H200 使用 CUDA 构建，MI300X 使用 ROCm 构建。两个平台共用 PyTorch 的 `torch.cuda` 流、事件和页锁定内存接口。后端固定为模块化 Triton MoE，关闭 AITER MoE、EPLB 和图捕获。使用 TP1/PP1、线性专家放置，DP 大于 1 时开启 EP。仅适用于本分支的 GPU Runner 和线性 EAGLE-3 或 AR。保留每次运行的配置和软件版本，分别比较各平台的结果。

## 采集条件

全局 batch 为 B，线性草稿长度为 d，验证长度 q = d + 1。默认在单机上分批运行，每批 B 个请求，全部结束后提交下一批。前向开始前，采集专用 Runner 用每个 rank 的实际请求状态进行判定。只有同时满足以下条件的整轮才写路由。

- 所有 rank 都在解码，每个 rank 恰好有 B / DP 个请求。
- 每个请求恰有 q 个输入位置和 d 个草稿。普通 AR 设 d=0，每请求一个位置。
- 每个 rank 都通过检查。任意 rank 处于 prefill、混合、空轮或尾批时，整个 EP 组跳过采集，推理继续。被拒绝的草稿仍属于合格验证轮，逐层保存。

多卡采集每次 target forward 在 DP 的 CPU 进程组上额外汇总一次 int32 标志。跳过的轮次只记一个空标记，不复制路由。采集时间包含同步、预填充和写盘开销，仅用于估算采集进度。常规 vLLM 启动不加载采集 Worker。

## 输入

从仓库根目录执行。准备脚本依赖 transformers，读取 Hugging Face 训练集还需 datasets。每行输入可以是 `{"id":"a","workload":"chat","prompt":"Explain gravity."}` 或带 `messages` 的聊天样例。使用不同输出路径，已存在的路径不会被覆盖。

```bash
cd examples/features/expert_trace
python prepare.py gsm8k smoke.jsonl --count 16
python prepare.py code code.jsonl --count 768
python prepare.py cnn cnn.jsonl --count 384
python prepare.py sharegpt chat.jsonl --sharegpt /data/ShareGPT_V3_unfiltered_cleaned_split.json --count 768
```

默认用 235B 的 tokenizer 做长度过滤。30B 可以加 `--tokenizer Qwen/Qwen3-30B-A3B-Instruct-2507`。保留原始 JSONL。更换序列上限时，按输入上限加生成预算和草稿余量设置 `--max-length`。长度筛选和去重后若不足指定数量，降低 count 或调整长度范围。

## 单机运行

两个平台都用一个 Python 入口自动启动各 DP 进程。H200 用 CUDA_VISIBLE_DEVICES，MI300X 用 ROCR_VISIBLE_DEVICES 选择可见卡，默认使用当前环境。先验收 30B 的单卡和八卡，再试 235B。每条命令选择一个全新的输出目录。

```bash
python collect.py smoke.jsonl /data/smoke30 --size 30b --dp 1 --batch 8 --depth 3 --tokens 64
python collect.py smoke.jsonl /data/ep30 --size 30b --dp 8 --batch 16 --depth 5 --tokens 64
python collect.py smoke.jsonl /data/ep235 --size 235b --dp 8 --batch 16 --depth 5 --tokens 64
python collect.py chat.jsonl /data/chat235 --size 235b --dp 8 --batch 128 --depth 5 --tokens 384 --defer-validation
python trace_store.py /data/chat235
```

可用 `--model` 和 `--draft` 指定本地权重目录。用 `--depth 0` 跑 AR。默认落盘 FP16 路由权重，`--precision float32` 保存 FP32，模型计算仍为 BF16。默认忽略 EOS 以维持固定 batch，`--no-ignore-eos` 允许自然停止。`--decode-only` 保留为兼容参数，所有采集均使用上述条件。

输入按行号对 DP 取模分配。请准备至少 B 条请求，B 是 DP 的整数倍。末尾不足一批的输入跳过，数量记入 `config.json` 的 `skipped_tail`。例如 60,801 条输入按 B=128 运行会处理 60,800 条，跳过最后 1 条。

## 校验与固定窗口

脚本核对各 rank 的原始输入行号、总轮数、逐轮采集决定及 DP 长度向量。没有合格轮次时会报错。默认读回所有分片，核对三个数组的 CRC32、Top-8、权重、每轮请求归属、实际位置、接受前缀、最终输出和索引后写入 `VERIFIED`。延迟校验时先写 `COLLECTED`，可将整个目录拷至 CPU 机器后运行 `trace_store.py`。复查开始时清除旧的 `VERIFIED`。旧格式仅按该版本记录的字段校验。

若需固定长度的对照窗口，运行以下命令。

```bash
python trace_store.py /data/chat235 --warmup 8 --window-steps 32
```

每个完整输入批次取第一段连续合格的区间。跳过 8 轮预热，选取随后 32 轮，跳过的 forward 或批次切换会中断连续计数。`decode_windows.json` 中的 `windows` 按从零开始的批次编号给出全局 step 左闭右开区间。若任一批次缺少足够的连续轮次，窗口筛选报错，`VERIFIED` 仅代表原始数据通过校验。可按输入长度分桶或增加输出预算并相应调整序列上限。

异常退出后换新目录重跑。大任务可拆成多个独立输入。每卡的 `stats.json` 记录卡型、运行栈、总轮数、采集轮数、复制行数和双缓冲等待时间。

## 回放

每个 rank 独立保存 `requests.jsonl`、`steps.jsonl`、`index.json` 和数字分片目录。用 `source_index` 找到输入文件中从零开始的行号，`external_id` 是离线 API 的请求号，`request` 是引擎内部请求 ID。每次重跑都需读取本次的 ID。跨卡按运行目录、rank 和 request 区分请求，按 step 对齐轮次。`steps.jsonl` 每行对应一个同步 forward，合格轮记录 DP 长度向量，跳过的轮次全组记为 null。

每个分片用 `events.jsonl` 的 start/count 切分 `tokens.npy`、`ids.npy`、`weights.npy`。tokens 两列为绝对位置和 target 输入 ID。ID 和权重形状均为 `[行, 层, 8]`。线性放置下，目的 rank 为 `expert_id // (128 // dp)`。

```python
from pathlib import Path
from trace_store import records, visits

rank = Path("/data/ep235/rank-0")
request = next(records(rank / "requests.jsonl"))
for event, tokens, ids, weights in visits(rank, request=request["request"]):
    for j, (position, token) in enumerate(tokens):
        used = j <= event["accepted"]
        print(event["step"], j, position, token, used, ids[j, 0], weights[j, 0])
```

请求可能在首个合格轮之前已经生成了一些 token。以绝对位置减去 prompt 长度定位 root 对应的输出下标。相邻采集轮之间若有跳过的 step，允许输出位置向前跳跃。验证块的 j=0 是 root，后面是提议 token。accepted 和 sampled 来自停止规则截断前的采样结果。分析 EOS 和长度上限时用 requests.jsonl 中的最终输出裁剪。回滚时同一位置有多个输入事件，应保留 step 和 j。最后生成的 token 可能没有作为下一轮输入。
