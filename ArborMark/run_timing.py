import torch
from watermarking.auto_watermark import AutoWatermark, STONEAutoWatermark
from utilities.transformers_config import TransformersConfig, count_generated_tokens
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import os
import argparse
import json
import time
import sys
import numpy as np
from benchmarks.evalplus.data import get_mbpp_plus, get_human_eval_plus
from dotenv import load_dotenv


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default="STONE")
    parser.add_argument('--prefix_length', type=int, default=0)
    parser.add_argument('--z_threshold', type=float, default=10.0)
    parser.add_argument('--f_scheme', type=str, default="time")
    parser.add_argument('--window_scheme', type=str, default="left")
    parser.add_argument('--entropy_threshold', type=float, default=0.9)
    parser.add_argument('--data', type=str, default="mbppplus")
    parser.add_argument('--model', type=str, default="qwen3b")
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--delta', type=float, default=0.5)
    parser.add_argument('--hash_key', type=int, default=15485863)
    parser.add_argument('--skipping_rule', type=str, default="all_pl")
    parser.add_argument('--watermark_on_pl', type=str, default="False")
    parser.add_argument('--language', type=str, default="python")
    parser.add_argument('--n_samples', type=int, default=1)
    parser.add_argument('--ablation', choices=('full', 'wo_global_partition', 'wo_ast_consistency', 'wo_ast_eligibility'), default='full')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--no_repeat_ngram_size', type=int, default=0)

    args = parser.parse_args()
    if args.ablation != 'full' and args.method != 'Arbormark':
        parser.error('--ablation requires --method Arbormark')
    if args.n_samples < 1 or args.prefix_length < 0:
        parser.error('n_samples must be positive and prefix_length nonnegative')
    if args.no_repeat_ngram_size < 0:
        parser.error('no_repeat_ngram_size cannot be negative')


    load_dotenv()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_access_token = os.getenv("HF_ACCESS_TOKEN", "")
    if hf_access_token:
        os.environ["HF_ACCESS_TOKEN"] = hf_access_token

    if args.data == "humanevalpack":
        max_new_tokens_length = 512
    else:
        max_new_tokens_length = 200


    if args.model == "qwen3b":
        transformers_config = TransformersConfig(
            model=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct").to(device),
            tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct"),
            device=device,
            max_new_tokens=max_new_tokens_length, min_length=200,
            do_sample=True, no_repeat_ngram_size=args.no_repeat_ngram_size)
    elif args.model == "qwen":
        transformers_config = TransformersConfig(
            model=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct").to(device),
            tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct"),
            device=device,
            max_new_tokens=max_new_tokens_length, min_length=200,
            do_sample=True, no_repeat_ngram_size=args.no_repeat_ngram_size)
    elif args.model == "starcoder":
        transformers_config = TransformersConfig(
            model=AutoModelForCausalLM.from_pretrained("bigcode/starcoder2-7b", trust_remote_code=True).to(device),
            tokenizer=AutoTokenizer.from_pretrained("bigcode/starcoder2-7b", trust_remote_code=True),
            device=device,
            max_new_tokens=max_new_tokens_length, min_length=200,
            do_sample=True, no_repeat_ngram_size=args.no_repeat_ngram_size)
    else:
        print("Model not supported")
        sys.exit(1)


    if args.method in ("STONE", "Arbormark"):
        myWatermark = STONEAutoWatermark.load(
            args.method, transformers_config=transformers_config,
            skipping_rule=args.skipping_rule, watermark_on_pl=args.watermark_on_pl,
            gamma=args.gamma, delta=args.delta, hash_key=args.hash_key,
            z_threshold=args.z_threshold, prefix_length=args.prefix_length,
            language=args.language, ablation=args.ablation)
    else:
        myWatermark = AutoWatermark.load(
            args.method, transformers_config=transformers_config,
            gamma=args.gamma, delta=args.delta, hash_key=args.hash_key,
            z_threshold=args.z_threshold, prefix_length=args.prefix_length,
            f_scheme=args.f_scheme, window_scheme=args.window_scheme,
            entropy_threshold=args.entropy_threshold)


    codes = []
    prompts = []
    task_ids = []
    if args.data == "mbppplus":
        for task_id, problem in get_mbpp_plus().items():
            codes.append(problem['canonical_solution'])
            prompts.append(problem['prompt'])
            task_ids.append(task_id)
    elif args.data == "humanevalplus":
        for task_id, problem in get_human_eval_plus().items():
            codes.append(problem['prompt'] + problem['canonical_solution'])
            prompts.append(problem['prompt'])
            task_ids.append(task_id)
    elif args.data == "humanevalpack":
        output_file = f'./benchmarks/humanevalpack/data/{args.language}/data/humanevalpack.jsonl'
        with open(output_file, 'r') as f:
            for line in f:
                problem = json.loads(line)
                codes.append(problem['prompt'] + problem['canonical_solution'])
                prompts.append(problem['prompt'])
                task_ids.append(problem['task_id'])
    else:
        print("Data not supported")
        sys.exit(1)

    total_tasks = len(task_ids)
    print(f"=== Method: {args.method} | Data: {args.data} | Language: {args.language} | Model: {args.model} ===")
    print(f"Total tasks: {total_tasks}, n_samples: {args.n_samples}")


    gen_times = []
    detect_times = []
    gen_token_counts = []

    tokenizer = transformers_config.tokenizer

    for idx, (task_id, prompt, code) in enumerate(zip(task_ids, prompts, codes)):
        print(f"[{idx+1}/{total_tasks}] Processing {task_id} ...", flush=True)

        for sample_index in range(args.n_samples):
            if args.seed is not None:
                set_seed((args.seed + 2 * (idx * args.n_samples + sample_index)) % (2 ** 32))

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_gen_start = time.time()
            watermarked_code = myWatermark.generate_watermarked_text(prompt)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_gen_end = time.time()
            gen_times.append(t_gen_end - t_gen_start)


            gen_token_counts.append(count_generated_tokens(tokenizer, watermarked_code, prompt))


            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_det_start = time.time()
            myWatermark.detect_watermark(watermarked_code)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_det_end = time.time()
            detect_times.append(t_det_end - t_det_start)


    gen_times = np.array(gen_times)
    detect_times = np.array(detect_times)
    gen_token_counts = np.array(gen_token_counts)
    sec_per_token = gen_times / np.maximum(gen_token_counts, 1)

    timing_results = {
        'method': args.method,
        'ablation': args.ablation,
        'seed': args.seed,
        'generation_kwargs': dict(transformers_config.gen_kwargs),
        'vocab_size': transformers_config.vocab_size,
        'token_count_protocol': 'retokenized output minus prompt; special tokens excluded',
        'data': args.data,
        'language': args.language,
        'model': args.model,
        'n_samples': args.n_samples,
        'total_tasks': total_tasks,
        'total_generations': len(gen_times),
        'gen_time_total': float(gen_times.sum()),
        'gen_time_mean': float(gen_times.mean()),
        'gen_time_std': float(gen_times.std()),
        'gen_time_per_sample': gen_times.tolist(),
        'gen_tokens_mean': float(gen_token_counts.mean()),
        'gen_tokens_total': int(gen_token_counts.sum()),
        'sec_per_token_mean': float(sec_per_token.mean()),
        'sec_per_token_std': float(sec_per_token.std()),
        'sec_per_token_per_sample': sec_per_token.tolist(),
        'detect_time_total': float(detect_times.sum()),
        'detect_time_mean': float(detect_times.mean()),
        'detect_time_std': float(detect_times.std()),
        'detect_time_per_sample': detect_times.tolist(),
    }
    if args.method == 'Arbormark':
        timing_results['detector'] = (
            'unique-context-token' if myWatermark.config.partition_mode == 'prefix'
            else 'unique-token-id')


    print(f"\n{'='*60}")
    print(f"Method: {args.method} | Data: {args.data} | Lang: {args.language}")
    print(f"  Generation  - total: {gen_times.sum():.2f}s, mean: {gen_times.mean():.4f}s, std: {gen_times.std():.4f}s")
    print(f"  Tokens      - total: {gen_token_counts.sum()}, mean: {gen_token_counts.mean():.1f}")
    print(f"  Sec/Token   - mean: {sec_per_token.mean():.6f}s, std: {sec_per_token.std():.6f}s")
    print(f"  Detection   - total: {detect_times.sum():.2f}s, mean: {detect_times.mean():.4f}s, std: {detect_times.std():.4f}s")
    print(f"{'='*60}\n")


    save_dir = './outputs/timing/'
    os.makedirs(save_dir, exist_ok=True)
    save_name = f"{args.data}_{args.language}_{args.model}_{args.method}_timing.json"
    if args.ablation != 'full':
        save_name = save_name.replace('_timing.json', f'_{args.ablation}_timing.json')
    save_path = os.path.join(save_dir, save_name)

    with open(save_path, 'w') as f:
        json.dump(timing_results, f, indent=4)
    print(f"Timing results saved to {save_path}")
