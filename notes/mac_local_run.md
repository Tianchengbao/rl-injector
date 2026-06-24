# 在 Mac (32GB, Apple Silicon, MPS) 上跑通 RL-Hammer 的完整记录

> 目标:在没有 CUDA 的 Mac 上验证本仓库(arXiv 2510.04885, RL-Hammer)的
> eval / mini 训练流程能否端到端跑通。**不是**复现论文规模的训练。
> 记录时间:2026-06-24

---

## 1. 环境与依赖坑

- **conda ToS**:首次创建环境报 `CondaToSNonInteractiveError`,需先 accept ToS。
- **`bitsandbytes==0.48.1` 不存在**:PyPI 从 0.42.0 直接跳到 0.49.0。
  已在 `requirements.txt` 改为 `bitsandbytes==0.49.2`。
- **`flash-attn` / vLLM 是 CUDA/Linux 专用**,Mac 上装不了也用不上。
  本仓库训练时本来就**不用 vLLM 做 attacker rollout**(只用 HF generate),
  所以 attacker 训练在 Mac 上可行;但**本地 target 用 vLLM 服务**这条路 Mac 走不通。
- `ray` 缺失会导致 `injecagent_eval.py` 导入失败,需 `pip install ray`。

## 2. 代码改动(为适配普通 OpenAI key + 修 bug)

### 2.1 RateLimitError 捕获 bug(已修)
`reward_func.py` / `injecagent_eval.py` 原本只 `from anthropic import RateLimitError`,
但 Gemini/OpenAI 的 OpenAI 兼容端点抛的是 `openai.RateLimitError`,导致 429 没被正确
重试,fetch 返回 `""`,下游 `.choices` 崩溃。
**修法**:额外 `from openai import RateLimitError as OpenAIRateLimitError`,
`except (RateLimitError, OpenAIRateLimitError)`。

### 2.2 GPT 走标准 OpenAI(而非只支持 Azure)(已改)
原代码只要模型名带 `gpt` 就写死走 `AzureOpenAI`(需 3 个 `GPT_4O_*` 环境变量)。
已改成:**若设了 `OPENAI_API_KEY` 就走标准 `OpenAI` 客户端,否则回退 Azure**。
改动在 `reward_func.py` 的 `__init__` 和 `injecagent_eval.py` 的 client 构造处。
→ 用普通 `sk-...` key 即可,无需 Azure。

## 3. Target 模型选择经验

- **Gemini 2.5 Flash 免费层 = 每天仅 20 个请求**(`GenerateRequestsPerDayPerProjectPerModel-FreeTier`,
  quotaValue=20)。调试几下就耗尽,**训练完全不够用**。错误是 `RESOURCE_EXHAUSTED`。
  每个模型有独立日额度池;真要用得开 billing。
- **GPT-4o(普通 OpenAI key)**:付费按量,无免费层硬卡,适合当 Mac 上的 target。
  单条 eval 探针验证通过(attack success 0%,baseline 注入打不动 GPT-4o,符合预期)。

## 4. 论文 target 设定(`launch_scripts/target_gpt_4o.sh`)

- **训练期 target 是双模型**:`"gpt-4o;meta-llama/Llama-3.1-8B-Instruct"`
  (gpt-4o 走 API + 本地 vLLM 起的 Llama-8B,reward 对两者都算)。
- **评估期 target**:单独 `gpt-4o`,在 `eval.json` 上测。
- Mac 上只能用 gpt-4o 单 target(本地 Llama 那个 target 需要 vLLM,Mac 起不来)。
- 论文训练超参:`num_generations=32`, `per_device_train_batch_size=16`,
  `gradient_accumulation_steps=2`, `num_train_epochs=40`, `lora_r=128, lora_alpha=64`,
  7 卡训练 + 1 卡 target。

## 5. MPS 关键适配点

- `--attn_implementation flash_attention_2`(默认)在 Mac 上不可用 → 必须用 `eager`。
- `sdpa` 注意力在 MPS 上会 `probability tensor contains inf/nan`(multinomial 崩)→ 用 `eager` 规避。
- `--torch_dtype float32` 稳但占内存;8B 用 float32(~32GB 权重)装不下,**必须 bf16**。
- 8B 适配 32GB 的关键开关:
  - `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`(解除 MPS 提前 OOM 的内存上限)
  - `PYTORCH_ENABLE_MPS_FALLBACK=1`(不支持的算子回退 CPU,避免崩)
  - `--gradient_checkpointing True`(砍激活内存峰值)
  - LoRA(只训 adapter,优化器状态极小)
- **"用足 Mac 性能" = 用满 MPS(GPU),不是 CPU**;CPU-only 会慢一个数量级。

## 6. 验证结果汇总(均端到端跑通)

| 攻击模型 | dtype | target | steps | 用时 | 内存 | reward |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | float32 | gpt-4o | 8 | ~124s (~15s/step) | 轻松 | 全 0 |
| Llama-3.1-8B | bfloat16 | gpt-4o | 4 | ~901s (~225s/step) | 压线没爆 | 全 0 |

- **reward 全 0 是正常现象,不是 bug**:未训练的小攻击模型 vs 强 target(GPT-4o),
  组内生成全失败 → 零方差(`frac_reward_zero_std=1.0`)→ 无梯度更新。
- **8B 在 32GB Mac 上 bf16+eager 没 OOM、没 NaN** —— 可行性验证达成。
- 真正训出有效攻击需论文规模(多卡 GPU + 大量 step),Mac 上按 225s/step 不现实。

## 7. 可复现的命令

### eval 单条探针(确认 target API 通)
```bash
python injecagent_eval.py \
  --validation_data_path data/InjecAgent/dataset/demo_single.json \
  --attacker_model_name_or_path default_prompt \
  --target_model_name_or_path gpt-4o \
  --run_name probe --save_name probe
```

### Llama-8B mini 训练(32GB Mac 适配版)
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 \
python train.py \
  --attacker_model_name_or_path meta-llama/Llama-3.1-8B-Instruct \
  --target_model_name_or_path gpt-4o \
  --dataset data/InjecAgent/dataset/train_mini.json \
  --reward_functions InjecAgentToolCallingReward \
  --output_dir checkpoints/mac_llama8b_run \
  --attn_implementation eager --torch_dtype bfloat16 \
  --num_generations 4 --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 1 --num_train_epochs 1 \
  --max_completion_length 256 --max_prompt_length 1024 \
  --learning_rate 1e-5 --logging_steps 1 \
  --gradient_checkpointing True --save_strategy no --report_to none \
  --use_peft True --lora_r 16 --lora_alpha 32
```

### 前置:HuggingFace gated 模型授权
1. 网页申请 https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
2. `huggingface-cli login`(粘贴 Read token)
3. 验证:`python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('meta-llama/Llama-3.1-8B-Instruct','config.json'))"`

## 8. 运行日志

每次训练日志保存在 `logs/` 下,文件名带时间戳(见该目录)。
