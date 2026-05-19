# AFD MoE Baseline

This directory records the standard SGLang MoE baseline for the A-F
disaggregation experiments described in `专题演讲.pptx`.

## Goal

The PPT proposes moving from fixed application-level batches toward:

- semi-async A-F execution, where attention and FFN/expert work are decoupled
  by internal execution batches;
- fully-async execution, where requests from different layers can enter
  attention-side and expert-side queues and be dynamically grouped by schedulers.

Before changing the runtime, use this baseline to pin down throughput, TTFT,
ITL, and end-to-end latency for an unmodified SGLang MoE server.

## Environment

Use an existing compatible conda env while forcing Python to load this repo:

```bash
source scripts/afd/activate_env.sh sglang
```

If a clean env is needed:

```bash
scripts/afd/create_dev_env.sh sglang_afd
source scripts/afd/activate_env.sh sglang_afd
```

By default `create_dev_env.sh` installs the core SGLang package only. Set
`SGLANG_AFD_INSTALL_EXTRAS=all` only when diffusion/modelopt extras are needed.

The activation script prints the actual `sglang.__file__`. It should point to
this repository's `python/sglang`, otherwise code edits here will not affect the
run.

## Model Choice

Default baseline:

```text
/WORK/PUBLIC/qianxueh_work/alchem/yys/models/qwen/Qwen1.5-MoE-A2.7B-Chat
```

Reasons:

- it is already local, avoiding download noise;
- it is a standard SGLang test MoE model (`Qwen2MoeForCausalLM`);
- it has 24 layers, 60 experts, top-4 routing, BF16 weights, and a 27 GB local
  checkpoint, so it is much more practical for first GPU bring-up than
  DeepSeek-V3.

Larger follow-up baselines:

- Mixtral-8x7B: use when a complete local checkpoint is available and 8-GPU TP
  is desired.
- DeepSeek-V3: use for large-scale EP experiments after the small baseline and
  instrumentation are stable.

## Run

Terminal 1:

```bash
source scripts/afd/activate_env.sh sglang
scripts/afd/run_moe_baseline.sh serve
```

Terminal 2:

```bash
source scripts/afd/activate_env.sh sglang
scripts/afd/run_moe_baseline.sh smoke
scripts/afd/run_moe_baseline.sh bench
```

Results are written under `benchmark/afd_moe/results/`.

Useful overrides:

```bash
TP_SIZE=2 EP_SIZE=1 PORT=30000 scripts/afd/run_moe_baseline.sh serve
NUM_PROMPTS=1024 REQUEST_RATE=32 MAX_CONCURRENCY=128 scripts/afd/run_moe_baseline.sh bench
```

For multi-GPU expert-parallel experiments, start with:

```bash
TP_SIZE=2 EP_SIZE=2 MOE_A2A_BACKEND=deepep scripts/afd/run_moe_baseline.sh serve
```

Only use DeepEP after confirming the cluster has the required GPU/NCCL/RDMA
setup; the single-GPU baseline intentionally keeps `MOE_A2A_BACKEND=none`.
