# Towards Semantically Robust Watermarking for LLM-Generated Code

ArborMark uses a tentative syntax tree to determine whether the model's highest-scoring token is eligible for watermark insertion. A keyed hash assigns each vocabulary token to a fixed green or red partition. At eligible positions, the generator increases the logits of green tokens. Within each function, forward and reverse maps record sampled token substitutions so that subsequent occurrences can reuse an earlier substitution.

For the full ArborMark method, detection parses the submitted code, selects eligible non-special token positions, and then deduplicates their token IDs. Each distinct eligible token ID contributes one observation, irrespective of its frequency. Let `u` be the number of distinct eligible token IDs and `g` the number assigned to the fixed green partition. The Unique score is `z = (g - gamma * u) / sqrt(u * gamma * (1 - gamma))`; an empty eligible set returns zero.

This counting rule follows Algorithm 4 in Appendix E of [Provable Robust Watermarking for AI-Generated Text](https://arxiv.org/abs/2306.17439) and `GPTWatermarkDetector.unidetect` in its official implementation, pinned to [Unigram-Watermark commit b96cdb4](https://github.com/XuandongZhao/Unigram-Watermark/blob/b96cdb4d52771e3cbd543a9d9aeeaec8d0790ca2/gptwm.py). ArborMark applies AST eligibility filtering before deduplication and retains its existing keyed partition, generation procedure, and configurable decision threshold. It does not adopt the reference implementation's shuffled fixed-size greenlist or dynamic threshold. Unique scores replace occurrence-based scores; detection metrics and threshold calibration must therefore be recomputed for this detector.

For the full method, the vocabulary partition is independent of the prefix. Prefix dependence is enabled only in the global-partition ablation; the prefix-length argument also remains available for the baselines.

Run the commands below from the directory containing this README.

## Repository Layout

```text
paper_submission/
|-- run.py
|-- run_timing.py
|-- requirements.txt
|-- watermarking/
|   |-- arbormark/
|   |   |-- arbormark.py
|   |   `-- ast_classifier.py
|   |-- stone/
|   |-- kgw/
|   |-- sweet/
|   |-- ewd/
|   |-- auto_watermark.py
|   `-- base.py
|-- benchmarks/
|   |-- evalplus/
|   `-- humanevalpack/
|-- transformations/
|-- utilities/
|-- exceptions/
|-- visualization/
|-- scripts/
`-- outputs/
```

## Environment Setup

Python 3.9 or newer is recommended. A CUDA GPU is recommended for reproducing the full experiments; the paper reports experiments on NVIDIA A100 GPUs.

Linux or macOS, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Windows PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the selected HuggingFace model requires authentication, set `HF_ACCESS_TOKEN` before running experiments.

Linux or macOS:

```bash
export HF_ACCESS_TOKEN="your_huggingface_token"
```

Windows PowerShell:

```powershell
$env:HF_ACCESS_TOKEN="your_huggingface_token"
```

## Experimental Setting

The following settings are used in the example commands.

| Item | Setting |
| --- | --- |
| Main model | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| Main command argument | `--model qwen3b` |
| Benchmarks | MBPP+, HumanEval+, HumanEvalPack-C++, HumanEvalPack-Java |
| Baselines | KGW, SWEET, EWD, STONE |
| Metrics | pass@1, perplexity, AUROC, TPR@5%FPR, runtime |
| Greenlist ratio | `--gamma 0.5` |
| Hash key | `--hash_key 15485863` |
| Binary z-score threshold | `--z_threshold 10.0` |
| Samples per task | `--n_samples 5` |
| N-gram repetition constraint (all methods) | Disabled: `--no_repeat_ngram_size 0` |
| MBPP+ watermark strength | `--delta 1.0` |
| HumanEval+ and HumanEvalPack watermark strength | `--delta 0.5` |

Supported model arguments:

```text
qwen3b      -> Qwen/Qwen2.5-Coder-3B-Instruct
qwen        -> Qwen/Qwen2.5-Coder-7B-Instruct
starcoder   -> bigcode/starcoder2-7b
```

Supported method arguments:

```text
Arbormark
STONE
KGW
SWEET
EWD
```

The implementation uses `--method Arbormark` for the ArborMark method name.

## Run ArborMark

The examples draw five watermarked samples per task.

### MBPP+

```bash
python run.py \
  --method Arbormark \
  --model qwen3b \
  --data mbppplus \
  --language python \
  --n_samples 5 \
  --prefix_length 0 \
  --gamma 0.5 \
  --delta 1.0 \
  --hash_key 15485863 \
  --z_threshold 10.0 \
  --skipping_rule all_pl \
  --watermark_on_pl False \
  --output_dir ./outputs/arbormark_mbppplus_qwen3b
```

### HumanEval+

```bash
python run.py \
  --method Arbormark \
  --model qwen3b \
  --data humanevalplus \
  --language python \
  --n_samples 5 \
  --prefix_length 0 \
  --gamma 0.5 \
  --delta 0.5 \
  --hash_key 15485863 \
  --z_threshold 10.0 \
  --skipping_rule all_pl \
  --watermark_on_pl False \
  --output_dir ./outputs/arbormark_humanevalplus_qwen3b
```

### HumanEvalPack-C++

```bash
python run.py \
  --method Arbormark \
  --model qwen3b \
  --data humanevalpack \
  --language cpp \
  --n_samples 5 \
  --prefix_length 0 \
  --gamma 0.5 \
  --delta 0.5 \
  --hash_key 15485863 \
  --z_threshold 10.0 \
  --skipping_rule all_pl \
  --watermark_on_pl False \
  --output_dir ./outputs/arbormark_humanevalpack_cpp_qwen3b
```

### HumanEvalPack-Java

```bash
python run.py \
  --method Arbormark \
  --model qwen3b \
  --data humanevalpack \
  --language java \
  --n_samples 5 \
  --prefix_length 0 \
  --gamma 0.5 \
  --delta 0.5 \
  --hash_key 15485863 \
  --z_threshold 10.0 \
  --skipping_rule all_pl \
  --watermark_on_pl False \
  --output_dir ./outputs/arbormark_humanevalpack_java_qwen3b
```

## Run the Baselines

Run the same commands while changing `--method` to a baseline name. For example, STONE on MBPP+:

```bash
python run.py \
  --method STONE \
  --model qwen3b \
  --data mbppplus \
  --language python \
  --n_samples 5 \
  --prefix_length 1 \
  --gamma 0.5 \
  --delta 1.0 \
  --hash_key 15485863 \
  --z_threshold 10.0 \
  --skipping_rule all_pl \
  --watermark_on_pl False \
  --output_dir ./outputs/stone_mbppplus_qwen3b
```

For KGW, SWEET, and EWD, use the same benchmark and model settings with the corresponding method name:

```bash
python run.py --method KGW --model qwen3b --data mbppplus --language python --n_samples 5 --prefix_length 1 --gamma 0.5 --delta 1.0 --hash_key 15485863 --z_threshold 10.0 --output_dir ./outputs/kgw_mbppplus_qwen3b
python run.py --method SWEET --model qwen3b --data mbppplus --language python --n_samples 5 --prefix_length 1 --gamma 0.5 --delta 1.0 --hash_key 15485863 --z_threshold 10.0 --output_dir ./outputs/sweet_mbppplus_qwen3b
python run.py --method EWD --model qwen3b --data mbppplus --language python --n_samples 5 --prefix_length 1 --gamma 0.5 --delta 1.0 --hash_key 15485863 --z_threshold 10.0 --output_dir ./outputs/ewd_mbppplus_qwen3b
```

Use `--delta 0.5` for HumanEval+ and HumanEvalPack baseline runs to match the paper setting.

## Component Ablation

Four configurations are available through `run.py --method Arbormark --ablation NAME`:

| Configuration | Vocabulary partition | Function-scope memory | Eligible positions |
| --- | --- | --- | --- |
| `full` | Fixed keyed hash | Enabled | AST-selected |
| `wo_global_partition` | Hash conditioned on preceding token IDs | Enabled | AST-selected |
| `wo_ast_consistency` | Fixed keyed hash | Disabled | AST-selected |
| `wo_ast_eligibility` | Fixed keyed hash | Enabled | All non-special token positions |

The prefix-conditioned variant uses the same token-membership hash and green-token probability as the full method, but derives its hash key from the preceding `prefix_length` token IDs. Its default context length is one, and detection excludes initial positions without sufficient context. Disabling AST consistency removes both forward-map reuse and reverse-map collision checks. Disabling AST eligibility removes the position gate in both generation and detection; the parser remains active during generation to locate function scopes for the retained memory component.

The three configurations with a fixed partition use the token-ID Unique score defined above. For `wo_global_partition`, the evidence unit is the tuple of the original `prefix_length` preceding token IDs and the current token ID. Each eligible tuple contributes once, with green membership determined by that original context. This adapts deduplication to the context-conditioned partition, consistent with the K-gram extension discussed in Appendix E; it is not the fixed-partition `unidetect` routine. Prefixes are taken from the original sequence, before filtering or deduplication. The same z-score formula applies with `u` and `g` counting distinct eligible tuples and their green hits. Run metadata distinguishes `unique-token-id` from `unique-context-token` detection.

Run all configurations with two independently generated samples per task:

```bash
python scripts/run_ablation.py --data mbppplus
python scripts/run_ablation.py --data humanevalplus
```

The runner uses the same model, task set, sample count, seed schedule, gamma, delta, and decoding settings for all four configurations. Samples are retained individually, without candidate reranking. Outputs are written to separate `outputs/ablation/<dataset>/<configuration>/` directories. Existing nonempty run directories are not overwritten. The two-sample setting supports component comparison; these commands do not claim to reproduce the paper's numerical tables.

N-gram blocking is disabled by default (`--no_repeat_ngram_size 0`) for ArborMark, all three component ablations, and all four baselines in both `run.py` and `run_timing.py`. The ablation runner uses the same setting. Controlled comparisons should retain this shared value across methods. Enabling a decoding constraint that blocks a previously recorded substitution causes an explicit error. Generation likewise stops if every candidate violates the reverse-map constraint; it does not silently disable consistency.

To inspect the complete workflow without loading a model or creating results:

```bash
python scripts/run_ablation.py --data mbppplus --evaluate --attacks --dry_run
```

To include symmetric code sanitization, EvalPlus functional correctness evaluation, and all four independent transformations:

Run commands containing `--evaluate` or `--evaluate_only` on Linux or in WSL. The bundled EvalPlus evaluator requires POSIX timers. Its partial-task option is enabled by the ablation runner, which verifies the evaluated task IDs and sample counts against the saved generation manifest.

```bash
python scripts/run_ablation.py --data mbppplus --evaluate --attacks
python scripts/run_ablation.py --data humanevalplus --evaluate --attacks
```

To assess previously generated outputs from this release, use the same generation arguments as the saved run:

```bash
python scripts/run_ablation.py --data mbppplus --evaluate_only --attacks
```

For a small execution check, add `--max_tasks 2 --n_samples 1 --output_dir ./outputs/ablation_check`. For one configuration, use `--variants wo_ast_consistency`. The same switches are accepted by `run_timing.py` through `--ablation`, `--seed`, and `--no_repeat_ngram_size`.

Each generated run records its effective configuration and raw clean AUROC/TPR@5%FPR in `clean_metrics.json`. The assessment stage checks that configurations share the same task IDs, sample counts, seeds, vocabulary size, and decoding settings. It rejects mismatched or obsolete detection protocols and never reranks candidates. Existing assessment files are not overwritten.

Assessment sanitizes both human reference code and generated code with the same EvalPlus routine and task entry point. For HumanEval+, the reference combines the function prompt and canonical completion before sanitization. Detection uses the resulting complete code snippet. Each transformation starts from the same sanitized sample; transformations are not chained. Attack seeds are independent of the ablation name, with defaults `--attack_seed 15485863 --max_attempts 16 --psi 5`. The first compilable modification is retained without consulting detector scores. If no modification is applicable, the clean sample is retained and recorded as unchanged.

The assessment writes `solutions-sanitized.jsonl`, `ablation_metrics.json`, optional `attack_details.jsonl`, and an aggregate `ablation_summary.json` into the run directories. The summary reports clean AUROC/TPR, each attack's all-sample and applicable-only metrics, modification rates, and `avg_post_trans_tpr`, the arithmetic mean of the four independent all-sample TPR@5%FPR values. Empty applicable subsets have null metrics. With `--evaluate`, `pass_at_1` is computed as the task-average fraction of samples passing both the base and extended EvalPlus tests. Source-file hashes and effective protocols are retained for traceability. These files are generated only when the commands are run; no generated solutions, metric files, logs, or experimental tables are included in this repository.

The attack implementation uses a fixed identifier vocabulary and one replacement per lexical binding. Loop peeling preserves the zero-iteration and `while ... else` branches and skips loops containing `break` or `continue`. Try-catch wrappers re-raise exceptions. Compilation checks and these safeguards do not establish semantic equivalence for arbitrary Python programs; the reported applicability rate is a syntactic criterion.

## Functional Correctness Evaluation

The generation script writes detector scores and generated programs. For Python benchmarks, pass@1 can be evaluated with the local EvalPlus-compatible tools.

From the project directory:

```bash
cd benchmarks/evalplus
```

Sanitize generated MBPP+ solutions:

```bash
python sanitize.py \
  --samples ../../outputs/arbormark_mbppplus_qwen3b/mbppplus_python_qwen3b_Arbormark_all_pl_False_0.5_1.0_15485863__watermarked_solutions.jsonl
```

Evaluate MBPP+ pass@1:

```bash
python evaluate.py \
  --dataset mbpp \
  --samples ../../outputs/arbormark_mbppplus_qwen3b/mbppplus_python_qwen3b_Arbormark_all_pl_False_0.5_1.0_15485863__watermarked_solutions-sanitized.jsonl
```

For HumanEval+, use `--dataset humaneval` and the generated HumanEval+ JSONL file:

```bash
python sanitize.py \
  --samples ../../outputs/arbormark_humanevalplus_qwen3b/humanevalplus_python_qwen3b_Arbormark_all_pl_False_0.5_0.5_15485863__watermarked_solutions.jsonl

python evaluate.py \
  --dataset humaneval \
  --samples ../../outputs/arbormark_humanevalplus_qwen3b/humanevalplus_python_qwen3b_Arbormark_all_pl_False_0.5_0.5_15485863__watermarked_solutions-sanitized.jsonl
```

Return to the project directory after evaluation:

```bash
cd ../..
```

## Detection Metrics

`run.py` stores continuous detector scores in `*_evaluation_results.pickle`. The pickle includes:

```text
human_detect_results
watermarked_detect_results
unwatermarked_detect_results
human_zscore
watermarked_zscore
unwatermarked_zscore
roc_aur-human-watermarked
fpr-human-watermarked
tpr-human-watermarked
thresholds-human-watermarked
average_perplexity_watermarked
average_perplexity_unwatermarked
avg_generation_time_s
avg_detection_time_s
avg_tokens_generated
avg_sec_per_token
```

AUROC and TPR@5%FPR are computed from continuous detector scores by sweeping the threshold. The fixed `--z_threshold 10.0` is used for binary watermark decisions and is not the threshold used to select the 5% false-positive-rate operating point.

## Semantic-Preserving Transformation Attack Evaluation

The paper evaluates robustness with four semantic-preserving transformations: identifier renaming, dead-code insertion, try-catch rewriting, and while-loop unrolling. The transformation utilities are located in:

```text
transformations/
```

Minimal example:

```bash
python -c "from transformations import perturb; code='def add(a, b):\n    return a + b\n'; result=perturb(code, depth=1, samples=1, psi=5); print(result[0]['result'])"
```

Transformation identifiers used by `perturb` include:

```text
2 -> local identifier renaming
3 -> dead-code insertion
4 -> while-loop unrolling
6 -> try-catch rewriting
7 -> randomly selected transformation
```

Example calls for the four robustness transformations:

```bash
python -c "from transformations import perturb; code='def add(a, b):\n    total = a + b\n    return total\n'; print(perturb(code, int_id=2, depth=1, samples=1)[0]['result'])"
python -c "from transformations import perturb; code='def add(a, b):\n    return a + b\n'; print(perturb(code, int_id=3, depth=1, samples=1)[0]['result'])"
python -c "from transformations import perturb; code='def f(n):\n    while n > 0:\n        n -= 1\n    return n\n'; print(perturb(code, int_id=4, depth=1, samples=1)[0]['result'])"
python -c "from transformations import perturb; code='def add(a, b):\n    return a + b\n'; print(perturb(code, int_id=6, depth=1, samples=1)[0]['result'])"
```

To evaluate post-transformation detection, apply a transformation to generated watermarked solutions, then call the same watermark detector on the transformed code and compute AUROC or TPR@5%FPR against the corresponding unwatermarked or human-code negative set.

## Runtime Evaluation

Use `run_timing.py` to reproduce the generation and detection timing measurements.

Both generation entry points use the tokenizer's complete vocabulary. Timing excludes prompt tokens from the generated-token denominator: output and prompt are re-tokenized with `add_special_tokens=False`, and their length difference is clamped at zero. This is a text-based count rather than a count captured directly from generation token IDs; special tokens removed during decoding are excluded. Raw timings from older releases that counted prompt tokens are not directly comparable.

MBPP+:

```bash
python run_timing.py \
  --method Arbormark \
  --model qwen3b \
  --data mbppplus \
  --language python \
  --n_samples 5 \
  --prefix_length 0 \
  --gamma 0.5 \
  --delta 1.0 \
  --hash_key 15485863 \
  --z_threshold 10.0 \
  --skipping_rule all_pl \
  --watermark_on_pl False
```

HumanEval+:

```bash
python run_timing.py \
  --method Arbormark \
  --model qwen3b \
  --data humanevalplus \
  --language python \
  --n_samples 5 \
  --prefix_length 0 \
  --gamma 0.5 \
  --delta 0.5 \
  --hash_key 15485863 \
  --z_threshold 10.0 \
  --skipping_rule all_pl \
  --watermark_on_pl False
```

Timing files are written to:

```text
outputs/timing/
```

## Output Files

For each `run.py` execution, the output directory contains:

```text
*_evaluation_results.pickle
*_watermarked_solutions.jsonl or *_watermarked_solutions.json
*_unwatermarked_solutions.jsonl or *_unwatermarked_solutions.json
```

For MBPP+ and HumanEval+, generated solutions are saved as JSONL files compatible with the local EvalPlus utilities. For HumanEvalPack, generated solutions are saved as JSON files grouped by task.

## Dataset Notes

MBPP+ and HumanEval+ are loaded through the local EvalPlus-compatible benchmark utilities. HumanEvalPack data for C++ and Java is included under:

```text
benchmarks/humanevalpack/data/
```

Local EvalPlus dataset overrides can be supplied with environment variables when needed.

Linux or macOS:

```bash
export MBPP_OVERRIDE_PATH="/path/to/MbppPlus.jsonl"
export HUMANEVAL_OVERRIDE_PATH="/path/to/HumanEvalPlus.jsonl"
```

Windows PowerShell:

```powershell
$env:MBPP_OVERRIDE_PATH="C:\path\to\MbppPlus.jsonl"
$env:HUMANEVAL_OVERRIDE_PATH="C:\path\to\HumanEvalPlus.jsonl"
```
