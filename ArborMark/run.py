import torch
from watermarking.auto_watermark import AutoWatermark, STONEAutoWatermark
from utilities.transformers_config import TransformersConfig, count_generated_tokens
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import os
import argparse
import pickle
import json
import time
from benchmarks.evalplus.data import get_mbpp_plus, get_human_eval_plus
import sklearn.metrics as metrics
import numpy as np
import sys
import os
from dotenv import load_dotenv
            
def get_roc_aur(human_z, machine_z):
    assert len(human_z) == len(machine_z)

    baseline_z_scores = np.array(human_z)
    watermark_z_scores = np.array(machine_z)
    all_scores = np.concatenate([baseline_z_scores, watermark_z_scores])

    baseline_labels = np.zeros_like(baseline_z_scores)
    watermarked_labels = np.ones_like(watermark_z_scores)
    all_labels = np.concatenate([baseline_labels, watermarked_labels])

    fpr, tpr, thresholds = metrics.roc_curve(all_labels, all_scores, pos_label=1)
    roc_auc = metrics.auc(fpr, tpr)
    
    return roc_auc, fpr, tpr, thresholds


def calculate_perplexity(text, tokenizer, model):
    encodings = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    encodings = {key: value.to(model.device) for key, value in encodings.items()}
    input_ids = encodings["input_ids"]
    with torch.no_grad():
        outputs = model(**encodings, labels=input_ids)
        loss = outputs.loss
        perplexity = torch.exp(loss).item()
    return perplexity


def calculate_average_perplexity(texts, tokenizer, model):
    perplexities = [calculate_perplexity(str(text), tokenizer, model) for text in texts]
    average_perplexity = sum(perplexities) / len(perplexities)
    return average_perplexity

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

    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--max_tasks', type=int, default=None)

    args = parser.parse_args()
    if args.ablation != 'full' and args.method != 'Arbormark':
        parser.error('--ablation requires --method Arbormark')
    if args.n_samples < 1 or args.prefix_length < 0:
        parser.error('n_samples must be positive and prefix_length nonnegative')
    if args.no_repeat_ngram_size < 0:
        parser.error('no_repeat_ngram_size cannot be negative')

    
    if args.max_tasks is not None and args.max_tasks < 1:
        parser.error('max_tasks must be positive')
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
        transformers_config = TransformersConfig(model=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct").to(device),
                                                tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct"),
                                                device=device,
                                                max_new_tokens=max_new_tokens_length,
                                                min_length=200,
                                                do_sample=True,
                                                no_repeat_ngram_size=args.no_repeat_ngram_size) 
    elif args.model == "qwen":
        transformers_config = TransformersConfig(model=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct").to(device),
                                                tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct"),
                                                device=device,
                                                max_new_tokens=max_new_tokens_length,
                                                min_length=200,
                                                do_sample=True,
                                                no_repeat_ngram_size=args.no_repeat_ngram_size)
    elif args.model == "starcoder":
        transformers_config = TransformersConfig(model=AutoModelForCausalLM.from_pretrained("bigcode/starcoder2-7b", trust_remote_code=True).to(device),
                                                tokenizer=AutoTokenizer.from_pretrained("bigcode/starcoder2-7b", trust_remote_code=True),
                                                device=device,
                                                max_new_tokens=max_new_tokens_length,
                                                min_length=200,
                                                do_sample=True,
                                                no_repeat_ngram_size=args.no_repeat_ngram_size)
    else:
        print("Model not supported")
        sys.exit(1)


    if args.method == "STONE":
        myWatermark = STONEAutoWatermark.load(args.method,
                                        transformers_config=transformers_config,
                                        skipping_rule=args.skipping_rule, watermark_on_pl=args.watermark_on_pl,
                                        gamma=args.gamma, delta=args.delta, hash_key=args.hash_key,
                                        z_threshold=args.z_threshold, prefix_length=args.prefix_length,
                                        language=args.language)
    elif args.method == "Arbormark":
        myWatermark = STONEAutoWatermark.load(args.method,
                                        transformers_config=transformers_config,
                                        skipping_rule=args.skipping_rule, watermark_on_pl=args.watermark_on_pl,
                                        gamma=args.gamma, delta=args.delta, hash_key=args.hash_key,
                                        z_threshold=args.z_threshold, prefix_length=args.prefix_length,
                                        language=args.language, ablation=args.ablation)
    else:
        myWatermark = AutoWatermark.load(args.method, 
                                        transformers_config=transformers_config, 
                                        gamma=args.gamma, 
                                        delta=args.delta, 
                                        hash_key=args.hash_key, 
                                        z_threshold=args.z_threshold, 
                                        prefix_length=args.prefix_length, 
                                        f_scheme=args.f_scheme, 
                                        window_scheme=args.window_scheme, 
                                        entropy_threshold=args.entropy_threshold)
        
    codes = []
    prompts = []
    task_ids = []
    data = []
    example_tests = []
    tests = []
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
                task_id = problem['task_id']
                codes.append(problem['prompt'] + problem['canonical_solution'])
                prompts.append(problem['prompt'])
                task_ids.append(task_id)
                example_tests.append(problem['example_test'])
                tests.append(problem['test'])
    else:
        print("Data not supported")
        sys.exit(1)


    if args.max_tasks is not None:
        codes, prompts, task_ids = (items[:args.max_tasks] for items in (codes, prompts, task_ids))

    watermarked_codes = []

    watermarked_detect_results = []

    unwatermarked_codes = []

    unwatermarked_detect_results = []

    human_code_detect_results = []

    average_perplexity_watermarked = []
    average_perplexity_unwatermarked = []

    generation_times = []
    detection_times = []
    generation_token_counts = []   


    tokenizer = transformers_config.tokenizer
    model = transformers_config.model
       
    total_tasks = len(task_ids)
    for idx, (task_id, prompt, code) in enumerate(zip(task_ids, prompts, codes)):
        print(f"[{idx+1}/{total_tasks}] Processing {task_id} ...", flush=True)
        watermarked_completions = []
        unwatermarked_completions = []

        for sample_index in range(args.n_samples):
            detect_result = myWatermark.detect_watermark(code)
            human_code_detect_results.append(detect_result['score'])

            if args.seed is not None:
                sample_seed = (args.seed + 2 * (idx * args.n_samples + sample_index)) % (2 ** 32)
                set_seed(sample_seed)
            t0 = time.time()
            watermarked_code = myWatermark.generate_watermarked_text(prompt)
            gen_time = time.time() - t0
            generation_times.append(gen_time)

            n_tokens = count_generated_tokens(tokenizer, watermarked_code, prompt)
            generation_token_counts.append(n_tokens)

            t0 = time.time()
            detect_result = myWatermark.detect_watermark(watermarked_code)
            detection_times.append(time.time() - t0)

            watermarked_completions.append(watermarked_code)
            watermarked_detect_results.append(detect_result['score'])

            if args.seed is not None:
                set_seed((sample_seed + 1) % (2 ** 32))
            unwatermarked_code = myWatermark.generate_unwatermarked_text(prompt)
            detect_result = myWatermark.detect_watermark(unwatermarked_code)
            unwatermarked_completions.append(unwatermarked_code)
            unwatermarked_detect_results.append(detect_result['score'])

        if args.data == 'humanevalpack':
            watermarked_codes.append(watermarked_completions)
            unwatermarked_codes.append(unwatermarked_completions)  
        elif args.data == 'mbppplus':
            for completion in watermarked_completions:
                watermarked_codes.append({"task_id": task_id, "solution": completion})
            for completion in unwatermarked_completions:
                unwatermarked_codes.append({"task_id": task_id, "solution": completion})
        else:
            for completion in watermarked_completions:
                output_task_id = task_id if str(task_id).startswith("HumanEval/") else f"HumanEval/{task_id}"
                watermarked_codes.append({"task_id": output_task_id, "solution": completion})
            for completion in unwatermarked_completions:
                output_task_id = task_id if str(task_id).startswith("HumanEval/") else f"HumanEval/{task_id}"
                unwatermarked_codes.append({"task_id": output_task_id, "solution": completion})            


    average_perplexity_watermarked_samples = []
    average_perplexity_unwatermarked_samples = []

    for i in range(args.n_samples):
        if args.data == 'mbppplus':
            watermarked_sample = [watermarked_codes[j]['solution'] for j in range(i, len(watermarked_codes), args.n_samples)]
            unwatermarked_sample = [unwatermarked_codes[j]['solution'] for j in range(i, len(unwatermarked_codes), args.n_samples)]
        elif args.data == 'humanevalpack':
            watermarked_sample = [watermarked_codes[j][i] for j in range(len(watermarked_codes))]
            unwatermarked_sample = [unwatermarked_codes[j][i] for j in range(len(unwatermarked_codes))]
        else:
            watermarked_sample = [watermarked_codes[j]['solution'] for j in range(i, len(watermarked_codes), args.n_samples)]
            unwatermarked_sample = [unwatermarked_codes[j]['solution'] for j in range(i, len(unwatermarked_codes), args.n_samples)]
      
        average_perplexity_watermarked_samples.append(calculate_average_perplexity(watermarked_sample, tokenizer, model))
        average_perplexity_unwatermarked_samples.append(calculate_average_perplexity(unwatermarked_sample, tokenizer, model))


    human_zscore = np.mean(human_code_detect_results)
    watermarked_zscore = np.mean(watermarked_detect_results)
    unwatermarked_zscore = np.mean(unwatermarked_detect_results)
    
    roc_aur_list = []
    fpr_list = []
    tpr_list = []
    thresholds_list = []

    roc_aur, fpr, tpr, thresholds = get_roc_aur(human_code_detect_results, watermarked_detect_results)
    roc_aur_list.append(roc_aur)
    fpr_list.append(fpr)
    tpr_list.append(tpr)
    thresholds_list.append(thresholds)

    eval_results = {}
    eval_results['tpr_at_5pct_fpr-human-watermarked'] = float(max(tpr[fpr <= 0.05], default=0.0))
    eval_results['protocol'] = {
        'method': args.method, 'ablation': args.ablation,
        'seed': args.seed, 'n_samples': args.n_samples,
        'dataset': args.data, 'model': args.model, 'language': args.language,
        'gamma': args.gamma, 'delta': args.delta, 'hash_key': args.hash_key,
        'generation_kwargs': dict(transformers_config.gen_kwargs),
        'vocab_size': transformers_config.vocab_size,
        'token_count_protocol': 'retokenized output minus prompt; special tokens excluded',
        'tasks': len(task_ids), 'task_ids': task_ids,
        'detector_input': 'complete returned text; HumanEval references include prompts',
    }
    if args.method == 'Arbormark':
        eval_results['protocol'].update({
            'partition_mode': myWatermark.config.partition_mode,
            'prefix_length': myWatermark.config.prefix_length,
            'scope_memory': myWatermark.config.scope_memory,
            'ast_eligibility': myWatermark.config.ast_eligibility,
            'vocab_size': myWatermark.config.vocab_size,
            'detector': ('unique-context-token' if myWatermark.config.partition_mode == 'prefix'
                         else 'unique-token-id'),
        })
    eval_results['human_detect_results'] = human_code_detect_results
    eval_results['watermarked_detect_results'] = watermarked_detect_results
    eval_results['unwatermarked_detect_results'] = unwatermarked_detect_results
    eval_results['human_zscore'] = human_zscore
    eval_results['watermarked_zscore'] = watermarked_zscore
    eval_results['unwatermarked_zscore'] = unwatermarked_zscore


    eval_results['roc_aur-human-watermarked'] = roc_aur_list
    eval_results['fpr-human-watermarked'] = fpr_list
    eval_results['tpr-human-watermarked'] = tpr_list
    eval_results['thresholds-human-watermarked'] = thresholds_list
    

    eval_results['average_perplexity_watermarked'] = average_perplexity_watermarked_samples
    eval_results['average_perplexity_unwatermarked'] = average_perplexity_unwatermarked_samples


    avg_gen_time = np.mean(generation_times)
    avg_det_time = np.mean(detection_times)
    avg_tokens = np.mean(generation_token_counts)
    avg_sec_per_token = avg_gen_time / avg_tokens if avg_tokens > 0 else 0.0
    eval_results['avg_generation_time_s'] = avg_gen_time
    eval_results['avg_detection_time_s'] = avg_det_time
    eval_results['avg_tokens_generated'] = avg_tokens
    eval_results['avg_sec_per_token'] = avg_sec_per_token
    print(f"[Timing] avg_generation_time={avg_gen_time:.3f}s  avg_detection_time={avg_det_time:.3f}s  avg_tokens={avg_tokens:.1f}  sec/token={avg_sec_per_token:.4f}")

    save_path = f'{args.output_dir}/' if args.output_dir else f'./outputs/{args.n_samples}samples/'

    if args.ablation != 'full' and args.output_dir is None:
        save_path += args.ablation + '/'
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, 'clean_metrics.json'), 'w', encoding='utf-8') as stream:
        json.dump({
            'protocol': eval_results['protocol'], 'auroc': float(roc_aur),
            'tpr_at_5pct_fpr': eval_results['tpr_at_5pct_fpr-human-watermarked'],
        }, stream, indent=2)


    with open(save_path + args.data + '_' + args.language + '_' + args.model + '_' + args.method + '_' + args.skipping_rule + '_' + str(args.watermark_on_pl) + '_' + str(args.gamma) + '_' + str(args.delta) + '_' + str(args.hash_key) + '_' + '_evaluation_results.pickle', 'wb') as f:
        pickle.dump(eval_results, f)
    
    if args.data == "humanevalpack":
        with open(save_path + args.data + '_' + args.language + '_' + args.model + '_' + args.method + '_' + args.skipping_rule + '_' + str(args.watermark_on_pl) + '_' + str(args.gamma) + '_' + str(args.delta) + '_' + str(args.hash_key) + '_' + '_watermarked_solutions.json', 'w') as f:
            json.dump(watermarked_codes, f, indent=4)        
    else:
        with open(save_path + args.data + '_' + args.language + '_' + args.model + '_' + args.method + '_' + args.skipping_rule + '_' + str(args.watermark_on_pl) + '_' + str(args.gamma) + '_' + str(args.delta) + '_' + str(args.hash_key) + '_' + '_watermarked_solutions.jsonl', 'w') as f:
            for item in watermarked_codes:
                f.write(json.dumps(item) + '\n')
            

    if args.data == "humanevalpack":
        with open(save_path + args.data + '_' + args.language + '_' + args.model + '_' + args.method + '_' + str(args.hash_key) + '_' + '_unwatermarked_solutions.json', 'w') as f:
            json.dump(unwatermarked_codes, f, indent=4)
    else:
        with open(save_path + args.data + '_' + args.language + '_' + args.model + '_' + args.method +'_' + str(args.hash_key) + '_' + '_unwatermarked_solutions.jsonl', 'w') as f:
            for item in unwatermarked_codes:
                f.write(json.dumps(item) + '\n')
