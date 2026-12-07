"""Run the four component configurations without distributing experimental outputs."""

import argparse
import hashlib
import json
import random
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("full", "wo_global_partition", "wo_ast_consistency", "wo_ast_eligibility")
ATTACKS = ("rename", "dead_code", "while_unroll", "try_catch")
MODELS = {'qwen3b': 'Qwen/Qwen2.5-Coder-3B-Instruct',
          'qwen': 'Qwen/Qwen2.5-Coder-7B-Instruct', 'starcoder': 'bigcode/starcoder2-7b'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', choices=('mbppplus', 'humanevalplus'), default='mbppplus')
    parser.add_argument('--model', choices=('qwen3b', 'qwen', 'starcoder'), default='qwen3b')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--n_samples', type=int, default=2)
    parser.add_argument('--seed', type=int, default=15485863)
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--delta', type=float, default=None)
    parser.add_argument('--hash_key', type=int, default=15485863)
    parser.add_argument('--z_threshold', type=float, default=10.0)
    parser.add_argument('--prefix_length', type=int, default=1,
                        help='Context length for wo_global_partition only.')
    parser.add_argument('--no_repeat_ngram_size', type=int, default=0)
    parser.add_argument('--max_tasks', type=int, default=None)
    parser.add_argument('--output_dir', type=Path, default=None)
    parser.add_argument('--evaluate', action='store_true', help='Also sanitize and evaluate pass@k with EvalPlus.')
    parser.add_argument('--evaluate_only', action='store_true', help='Evaluate existing outputs without generation.')
    parser.add_argument('--attacks', action='store_true', help='Evaluate four independent transformations and their mean TPR.')
    parser.add_argument('--attack_seed', type=int, default=15485863)
    parser.add_argument('--max_attempts', type=int, default=16)
    parser.add_argument('--psi', type=int, default=5)
    parser.add_argument('--dry_run', action='store_true', help='Print commands without loading models or writing results.')
    args = parser.parse_args(argv)
    if args.n_samples < 1 or args.prefix_length < 1 or args.no_repeat_ngram_size < 0:
        parser.error('n_samples and prefix_length must be positive; no_repeat_ngram_size must be nonnegative')
    if args.max_tasks is not None and args.max_tasks < 1:
        parser.error('max_tasks must be positive')
    if not 0 < args.gamma < 1 or (args.delta is not None and args.delta <= 0):
        parser.error('gamma must lie in (0, 1) and delta must be positive')
    if len(args.variants) != len(set(args.variants)):
        parser.error('variants must not contain duplicates')
    if args.max_attempts < 1 or args.psi < 1:
        parser.error('max_attempts and psi must be positive')
    if args.delta is None:
        args.delta = 1.0 if args.data == 'mbppplus' else 0.5
    args.output_dir = (args.output_dir or ROOT / 'outputs' / 'ablation' / args.data).resolve()
    return args


def commands(args, variant):
    output = args.output_dir / variant
    prefix = args.prefix_length if variant == 'wo_global_partition' else 0
    generate = [sys.executable, str(ROOT / 'run.py'),
                '--method', 'Arbormark', '--ablation', variant,
                '--data', args.data, '--model', args.model, '--language', 'python',
                '--n_samples', str(args.n_samples), '--seed', str(args.seed),
                '--prefix_length', str(prefix), '--gamma', str(args.gamma),
                '--delta', str(args.delta), '--hash_key', str(args.hash_key),
                '--z_threshold', str(args.z_threshold),
                '--no_repeat_ngram_size', str(args.no_repeat_ngram_size),
                '--output_dir', str(output)]
    if args.max_tasks is not None:
        generate += ['--max_tasks', str(args.max_tasks)]
    jobs = [] if args.evaluate_only else [(generate, ROOT)]
    return jobs


def correctness_command(args, variant):
    return [sys.executable, 'evaluate.py', '--dataset',
            'mbpp' if args.data == 'mbppplus' else 'humaneval', '--samples',
            str(args.output_dir / variant / 'solutions-sanitized.jsonl'), '--allow_partial', 'True']


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def roc(human, marked):
    from sklearn.metrics import roc_curve, auc
    if not human or not marked:
        return {'auroc': None, 'tpr_at_5pct_fpr': None}
    fpr, tpr, _ = roc_curve([0] * len(human) + [1] * len(marked), human + marked)
    return {'auroc': float(auc(fpr, tpr)),
            'tpr_at_5pct_fpr': float(max(tpr[fpr <= .05], default=0.0))}


def parses(code):
    try:
        compile(code, '<ablation-sample>', 'exec')
        return True
    except (SyntaxError, ValueError, TypeError):
        return False


def attack_with_retries(code, attack, psi, base_seed, sample_index, max_attempts):
    import libcst as cst
    from transformations import (t_rename_local_variables, t_add_dead_code,
                                 t_unroll_whiles, t_wrap_try_catch)
    transforms = dict(zip(ATTACKS, (t_rename_local_variables, t_add_dead_code,
                                   t_unroll_whiles, t_wrap_try_catch)))
    if not parses(code):
        return code, None
    state = random.getstate()
    try:
        for attempt in range(max_attempts):
            # Matches the supplied protocol: method-independent, one-round seeds.
            payload = f'{base_seed}:{attack}:1:{sample_index}:{attempt}'.encode('utf-8')
            random.seed(int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big'))
            try:
                changed, candidate = transforms[attack](cst.parse_module(code), psi=psi)
            except (SyntaxError, ValueError, TypeError, cst.ParserSyntaxError):
                continue
            if changed and candidate != code and parses(candidate):
                return candidate, attempt + 1
    finally:
        random.setstate(state)
    return code, None


def validate_runs(args):
    """Reject mixed task sets, decoding settings, or obsolete detection protocols."""
    loaded, common = {}, None
    varying = {'ablation', 'partition_mode', 'prefix_length', 'scope_memory',
               'ast_eligibility', 'detector'}
    for variant in args.variants:
        directory = args.output_dir / variant
        protocol = json.loads((directory / 'clean_metrics.json').read_text(encoding='utf-8'))['protocol']
        expected = {'method': 'Arbormark', 'dataset': args.data, 'model': args.model,
                    'language': 'python', 'gamma': args.gamma, 'delta': args.delta,
                    'hash_key': args.hash_key, 'n_samples': args.n_samples, 'seed': args.seed,
                    'ablation': variant, 'scope_memory': variant != 'wo_ast_consistency',
                    'ast_eligibility': variant != 'wo_ast_eligibility',
                    'partition_mode': 'prefix' if variant == 'wo_global_partition' else 'global',
                    'prefix_length': args.prefix_length if variant == 'wo_global_partition' else 0,
                    'detector': 'unique-context-token' if variant == 'wo_global_partition' else 'unique-token-id'}
        if any(protocol.get(k) != v for k, v in expected.items()):
            raise ValueError(f'{variant}: saved protocol does not match the requested configuration.')
        if protocol['generation_kwargs']['no_repeat_ngram_size'] != args.no_repeat_ngram_size:
            raise ValueError(f'{variant}: decoding settings do not match.')
        shared = {k: v for k, v in protocol.items() if k not in varying}
        if common is not None and common != shared:
            raise ValueError('Ablations must share task IDs, seeds, vocabulary and decoding settings.')
        common = shared
        task_ids = protocol['task_ids']
        if not task_ids or len(set(task_ids)) != len(task_ids) or protocol['tasks'] != len(task_ids):
            raise ValueError(f'{variant}: invalid task manifest.')
        matches = list(directory.glob('*__watermarked_solutions.jsonl'))
        if len(matches) != 1:
            raise ValueError(f'{variant}: expected exactly one generated solution file.')
        rows = read_jsonl(matches[0])
        if Counter(row['task_id'] for row in rows) != Counter({t: args.n_samples for t in task_ids}):
            raise ValueError(f'{variant}: sample counts or task IDs do not match the manifest.')
        # Preserve the same task/sample order even if a source JSONL was reordered.
        rows = [row for task_id in task_ids for row in rows if row['task_id'] == task_id]
        loaded[variant] = (protocol, rows, hashlib.sha256(matches[0].read_bytes()).hexdigest())
    return loaded


def assess_variant(args, variant, protocol, rows, tasks, watermark, sanitize):
    """Use symmetric normalization and apply every attack to the same clean code."""
    directory = args.output_dir / variant
    human = []
    for task_id in protocol['task_ids']:
        task = tasks[task_id]
        reference = task['canonical_solution']
        if args.data == 'humanevalplus':
            reference = task['prompt'] + reference
        human.append(float(watermark.detect_watermark(
            sanitize(reference, entrypoint=task['entry_point']))['score']))
    normalized = [{'task_id': row['task_id'], 'solution': sanitize(
        row['solution'], entrypoint=tasks[row['task_id']]['entry_point'])} for row in rows]
    clean = [float(watermark.detect_watermark(row['solution'])['score']) for row in normalized]
    write_jsonl(directory / 'solutions-sanitized.jsonl', normalized)
    report = {'protocol': protocol, 'clean_sanitized': roc(human, clean),
              'samples': len(rows), 'human_references': len(human),
              'parseable_after_sanitize': sum(parses(row['solution']) for row in normalized),
              'pass_at_1': None, 'attacks': {}, 'avg_post_trans_tpr': None}
    if args.attacks:
        details = []
        for attack in ATTACKS:
            scores, applicable = [], []
            for index, row in enumerate(normalized):
                text, attempt = attack_with_retries(row['solution'], attack, args.psi,
                    args.attack_seed, index, args.max_attempts)
                value = float(watermark.detect_watermark(text)['score'])
                scores.append(value)
                if attempt is not None:
                    applicable.append(value)
                details.append({'attack': attack, 'index': index, 'task_id': row['task_id'],
                                'changed': attempt is not None, 'selected_attempt': attempt,
                                'score': value})
            report['attacks'][attack] = {'changed': len(applicable), 'total': len(scores),
                'modification_rate': len(applicable) / len(scores),
                'all': roc(human, scores), 'applicable_only': roc(human, applicable)}
        report['avg_post_trans_tpr'] = sum(
            report['attacks'][name]['all']['tpr_at_5pct_fpr'] for name in ATTACKS) / len(ATTACKS)
        write_jsonl(directory / 'attack_details.jsonl', details)
    return report


def assess_runs(args):
    loaded = validate_runs(args)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'benchmarks' / 'evalplus'))
    from transformers import AutoTokenizer
    from benchmarks.evalplus.data import get_mbpp_plus, get_human_eval_plus
    from sanitize import sanitize
    from utilities.transformers_config import TransformersConfig
    from watermarking.arbormark.arbormark import Arbormark
    tasks = get_mbpp_plus() if args.data == 'mbppplus' else get_human_eval_plus()
    tokenizer = AutoTokenizer.from_pretrained(MODELS[args.model])
    config = TransformersConfig(None, tokenizer, device='cpu')
    summary = {'protocol': 'paper-components-symmetric-sanitization',
               'selection': 'all samples retained; no candidate reranking',
               'normalization': 'EvalPlus sanitize with task entry point for both human and generated code',
               'attack_seed': args.attack_seed, 'max_attempts': args.max_attempts, 'psi': args.psi,
               'attack_order': list(ATTACKS) if args.attacks else [],
               'attack_acceptance': 'first compilable modification; no semantic equivalence proof',
               'avg_post_trans_tpr_definition': 'arithmetic mean of four independent all-sample TPR values',
               'source_sha256': {}, 'variants': {}}
    if any(task_id not in tasks for protocol, _, _ in loaded.values() for task_id in protocol['task_ids']):
        raise ValueError('A saved task is absent from the selected dataset.')
    for variant, (protocol, rows, digest) in loaded.items():
        if len(tokenizer) != protocol['vocab_size']:
            raise ValueError('Tokenizer vocabulary differs from the generation manifest.')
        watermark = Arbormark(config, gamma=args.gamma, delta=args.delta, hash_key=args.hash_key,
            z_threshold=args.z_threshold, language='python', ablation=variant,
            prefix_length=args.prefix_length, skipping_rule='all_pl', watermark_on_pl='False')
        report = assess_variant(args, variant, protocol, rows, tasks, watermark, sanitize)
        if args.evaluate or args.evaluate_only:
            subprocess.run(correctness_command(args, variant), cwd=ROOT / 'benchmarks' / 'evalplus', check=True)
            result = json.loads((args.output_dir / variant / 'solutions-sanitized_eval_results.json').read_text(encoding='utf-8'))
            evaluated = result['eval']
            if Counter({key: len(values) for key, values in evaluated.items()}) != Counter(
                    {key: args.n_samples for key in protocol['task_ids']}):
                raise ValueError('Functional evaluation does not match the task/sample manifest.')
            report['pass_at_1'] = sum(sum(row['base_status'] == row['plus_status'] == 'pass'
                for row in values) / len(values) for values in evaluated.values()) / len(evaluated)
        summary['source_sha256'][variant] = digest
        summary['variants'][variant] = report
        (args.output_dir / variant / 'ablation_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (args.output_dir / 'ablation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"Assessment saved to {args.output_dir / 'ablation_summary.json'}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if not args.dry_run:
        if (args.evaluate or args.evaluate_only or args.attacks) and (args.output_dir / 'ablation_summary.json').exists():
            raise FileExistsError('An assessment already exists; choose a fresh output directory.')
        for variant in args.variants:
            output = args.output_dir / variant
            if not args.evaluate_only and output.exists() and any(output.iterdir()):
                raise FileExistsError(f'{output} is not empty; choose a new output directory.')
            if args.evaluate_only and not (output / 'clean_metrics.json').is_file():
                raise FileNotFoundError(f'No saved run in {output}.')
            if args.evaluate_only and any((output / name).exists() for name in (
                    'solutions-sanitized.jsonl', 'solutions-sanitized_eval_results.json',
                    'attack_details.jsonl', 'ablation_metrics.json')):
                raise FileExistsError(f'{output}: assessment files already exist.')
    for variant in args.variants:
        print(f'Configuration: {variant}', flush=True)
        for command, cwd in commands(args, variant):
            print(f'[{cwd}] {shlex.join(command)}', flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=cwd, check=True)
        if not args.dry_run:
            metrics = json.loads((args.output_dir / variant / 'clean_metrics.json').read_text(encoding='utf-8'))
            print(f"AUROC={metrics['auroc']:.6f}; TPR@5%FPR={metrics['tpr_at_5pct_fpr']:.6f}", flush=True)
        if args.dry_run and (args.evaluate or args.evaluate_only or args.attacks):
            print('Assessment: symmetric sanitization and clean detection'
                  + ('; four independent attacks and mean TPR' if args.attacks else ''))
            if args.evaluate or args.evaluate_only:
                print(shlex.join(correctness_command(args, variant)))
    if not args.dry_run and (args.evaluate or args.evaluate_only or args.attacks):
        assess_runs(args)


if __name__ == '__main__':
    main()
