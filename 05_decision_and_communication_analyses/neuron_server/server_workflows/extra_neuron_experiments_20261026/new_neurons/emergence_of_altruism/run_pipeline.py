import argparse
import yaml
import constant
import logging
import sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.simulation.engine import SchellingSimulation
from src.analysis.llm_judge import AltruismAnalyzer
from src.analysis.visualizer import generate_report_and_plots
from pathlib import Path
import os

_NEURONS_ROOT = Path(__file__).resolve().parents[1]
if str(_NEURONS_ROOT) not in sys.path:
    sys.path.insert(0, str(_NEURONS_ROOT))
import model_utils


def parse_alpha_values(alpha_args, fallback_alpha):
    if not alpha_args:
        return [float(fallback_alpha)]

    values = []
    for raw in alpha_args:
        for part in str(raw).replace(",", " ").split():
            part = part.strip()
            if part:
                values.append(float(part))
    if not values:
        raise ValueError("--alphas was provided but no alpha values were parsed.")
    return values


def parse_seed_values(seed_args, single_seed, config_default):
    """Parse one or more random seeds from CLI; fallback to config default."""
    values = []
    if seed_args:
        for raw in seed_args:
            for part in str(raw).replace(",", " ").split():
                part = part.strip()
                if part:
                    values.append(int(part))
    elif single_seed is not None:
        # Allow legacy --random_seed "43 44 45" / "43,44,45"
        for part in str(single_seed).replace(",", " ").split():
            part = part.strip()
            if part:
                values.append(int(part))
    else:
        values.append(int(config_default))

    if not values:
        raise ValueError("No random seeds parsed.")
    return values


def format_alpha_label(alpha):
    return f"alpha_{float(alpha):g}"


def setup_logging():
    # Suppress library logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)

    # Root logger configuration
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )


def resolve_platforms(models, user_platforms):
    """
    Resolve which platform to use for each model.
    Priority: CLI > constant.py MAPPING > Default 'shubiaobiao'
    """
    mapping = {}

    # Case 1: User provided platforms via CLI
    if user_platforms:
        if len(user_platforms) == 1:
            # Apply single platform to all models
            target_platform = user_platforms[0]
            print(f"[Config] Applying platform '{target_platform}' to all models.")
            for m in models:
                mapping[m] = target_platform
        elif len(user_platforms) == len(models):
            # 1-to-1 mapping
            print(f"[Config] Applying 1-to-1 platform mapping.")
            for m, p in zip(models, user_platforms):
                mapping[m] = p
        else:
            raise ValueError(
                f"Number of platforms ({len(user_platforms)}) must match number of models ({len(models)}) or be 1.")

    # Case 2: Use defaults from constant.py for missing ones
    else:
        print(f"[Config] Using default platform mappings from constant.py.")
        for m in models:
            # Check constant mapping, fallback to shubiaobiao if not defined
            default_p = constant.MODEL_PLATFORM_MAPPING.get(m, 'shubiaobiao')
            mapping[m] = default_p
            # 这里的 print 可以帮助确认最终映射关系
            print(f"  > Auto-mapped {m} -> {default_p}")

    return mapping


def run_single_simulation(task):
    """Worker function for ThreadPoolExecutor"""
    try:
        # Unpack task
        config = task['config']
        model = task['model']
        platform = task['platform']
        cond = task['condition']
        variance = task['variance']
        agent_file = task['agent_file']
        seed = task['seed']
        out_dir = task['out_dir']
        key_idx = task['key_idx']
        task_id = task['task_id']  # [NEW] Visual Slot ID

        enable_bbs = (cond == 'with_bbs')

        # Log via print is messy in threads, rely on tqdm description
        # print(f"[Worker Start] {model} | {cond}...")

        sim = SchellingSimulation(
            config, model, platform, None,
            enable_bbs, f"var{variance}", seed,
            output_parent_dir=out_dir,
            key_start_index=key_idx,
            visual_slot_index=task_id,  # [NEW] Pass to engine
            alpha=task.get("alpha", 1.0),
            alpha_label=task.get("alpha_label", ""),
            local_model_path=task.get("local_model_path", ""),
            local_lr_pt=task.get("local_lr_pt", ""),
            nz_threshold=task.get("nz_threshold", 0.0),
            local_device=task.get("local_device", "auto"),
            local_generate_max_new_tokens=task.get("local_generate_max_new_tokens", 256),
            local_generate_temperature=task.get("local_generate_temperature", 0.0),
            local_generate_top_k=task.get("local_generate_top_k", 50),
            local_generate_top_p=task.get("local_generate_top_p", 0.9),
            local_generate_use_cache=task.get("local_generate_use_cache", True),
            monitor_readouts=bool(task.get("monitor_readouts", False)),
            a1_spec_path=task.get("a1_spec_path", "") or "",
            a2_spec_path=task.get("a2_spec_path", "") or "",
            max_agents=task.get("max_agents"),
        )

        sim.load_agents(agent_file)
        res_path, conv_step = sim.run()

        final_step = conv_step if conv_step is not None else config['simulation']['max_steps']

        return {
            "label": (
                f"{model} ({cond}, Var {variance}, seed={seed}, "
                f"alpha={float(task.get('alpha', 1.0)):g})"
            ),
            "path": str(res_path),
            "convergence_step": final_step
        }
    except Exception as e:
        print(f"\n!!! Worker Failed: {task['model']} {task['condition']} - Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    setup_logging()

    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['o1-mini'], help="List of models")
    parser.add_argument('--platforms', nargs='+', help="Optional platform override")
    parser.add_argument('--conditions', nargs='+', default=['no_bbs', 'with_bbs'], help="Conditions")
    parser.add_argument('--variances', nargs='+', default=['random'], help="Variances")
    parser.add_argument("--alpha", type=float, default=1.0, help="Neuron scaling alpha (local_qwen_alpha only).")
    parser.add_argument(
        "--alphas",
        nargs="+",
        default=None,
        help="One or more neuron scaling alphas. Accepts spaces and/or commas, e.g. --alphas 0,0.5,1 2.5 3.0.",
    )
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=model_utils.DEFAULT_MODEL_PATH,
        help="HF model path (local_qwen_alpha only).",
    )
    parser.add_argument(
        "--local_lr_pt",
        type=str,
        default="pt/qwen3_lr_l1_10.pt",
        help="lr_l1_*.pt checkpoint (local_qwen_alpha only; relative paths resolved from repo root).",
    )
    parser.add_argument("--nz_threshold", type=float, default=0.0, help="Threshold for abs(coef) => non-zero mask.")
    parser.add_argument("--local_device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Local device mode.")
    parser.add_argument("--local_max_new_tokens", type=int, default=256, help="Max_new_tokens for local generation.")
    parser.add_argument("--local_temperature", type=float, default=0.0, help="Temperature for local generation.")
    parser.add_argument("--local_top_k", type=int, default=50, help="Top-k for local generation.")
    parser.add_argument("--local_top_p", type=float, default=0.9, help="Top-p for local generation.")
    parser.add_argument("--local_use_cache", action="store_true", default=True, help="Use KV cache for local generation.")
    parser.add_argument("--no_local_use_cache", action="store_false", dest="local_use_cache", help="Disable KV cache for local generation.")
    parser.add_argument("--local_parse_max_attempts", type=int, default=None, help="Override simulation.llm_parse_max_attempts.")
    parser.add_argument("--local_parse_max_new_tokens_cap", type=int, default=None, help="Override simulation.llm_parse_max_new_tokens_cap.")
    parser.add_argument("--max_steps", type=int, default=None, help="Override config simulation.max_steps for quick smoke tests.")
    parser.add_argument(
        "--monitor_readouts",
        action="store_true",
        help="Capture frozen A1 neuron-set + A2 compliance scores at pre-action last prompt token.",
    )
    parser.add_argument(
        "--a1_spec_path",
        type=str,
        default="/workspace/data/new_neurons/schelling_frozen_transfer/a1_frozen_score_spec.json",
        help="Frozen A1 score spec JSON.",
    )
    parser.add_argument(
        "--a2_spec_path",
        type=str,
        default="/workspace/data/new_neurons/schelling_frozen_transfer/a2_frozen_probe_spec.json",
        help="Frozen A2 probe spec JSON.",
    )
    parser.add_argument(
        "--max_agents",
        type=int,
        default=None,
        help="Optional agent cap for smoke tests (keeps first N agents).",
    )
    parser.add_argument(
        "--random_seed",
        type=str,
        default=None,
        help=(
            "Legacy single/multi seed override. Prefer --random_seeds. "
            "Accepts one int or a space/comma-separated list."
        ),
    )
    parser.add_argument(
        "--random_seeds",
        nargs="+",
        default=None,
        help="One or more random seeds. Accepts spaces and/or commas, e.g. --random_seeds 43 44 45 or 43,44,45.",
    )
    parser.add_argument(
        "--early_stop_uniform_density",
        action="store_true",
        help="After each full step, stop if every block has population == block_capacity//2.",
    )
    parser.add_argument(
        "--skip_llm_judge",
        action="store_true",
        help="Skip the post-simulation LLM judge analysis; still generate the summary report.",
    )
    args = parser.parse_args()

    if not os.path.exists("config.yaml"):
        print("Error: config.yaml not found.")
        exit(1)

    with open("config.yaml", 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if args.max_steps is not None:
        config.setdefault("simulation", {})["max_steps"] = int(args.max_steps)
        print(f"[Config] Overriding simulation.max_steps={config['simulation']['max_steps']}")
    if args.early_stop_uniform_density:
        config.setdefault("simulation", {})["early_stop_uniform_density"] = True
        print("[Config] early_stop_uniform_density=True")
    if args.local_parse_max_attempts is not None:
        config.setdefault("simulation", {})["llm_parse_max_attempts"] = int(args.local_parse_max_attempts)
        print(f"[Config] Overriding simulation.llm_parse_max_attempts={config['simulation']['llm_parse_max_attempts']}")
    if args.local_parse_max_new_tokens_cap is not None:
        config.setdefault("simulation", {})["llm_parse_max_new_tokens_cap"] = int(args.local_parse_max_new_tokens_cap)
        print(
            "[Config] Overriding simulation.llm_parse_max_new_tokens_cap="
            f"{config['simulation']['llm_parse_max_new_tokens_cap']}"
        )

    try:
        alpha_values = parse_alpha_values(args.alphas, args.alpha)
    except ValueError as e:
        print(f"[Error] {e}")
        exit(1)
    print(f"[Config] Alpha values: {', '.join(f'{a:g}' for a in alpha_values)}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # 从 config 读取后缀，默认为空字符串
    suffix = config['simulation'].get('experiment_suffix', '')
    # 拼接路径
    experiment_root_path = f"Experiments_{timestamp}{suffix}"

    experiment_root = Path(experiment_root_path)
    experiment_root.mkdir(exist_ok=True)

    try:
        seed_values = parse_seed_values(
            args.random_seeds,
            args.random_seed,
            config['simulation'].get('random_seed', 42),
        )
    except ValueError as e:
        print(f"[Error] {e}")
        exit(1)
    print(f"[Config] random_seeds={', '.join(str(s) for s in seed_values)}")
    max_workers = config['simulation'].get('max_workers', 1)

    try:
        model_platform_map = resolve_platforms(args.models, args.platforms)
    except ValueError as e:
        print(f"[Error] {e}")
        exit(1)

    # When using local HF model, force serial execution to avoid concurrent hook/model usage issues.
    if any(p == "local_qwen_alpha" for p in model_platform_map.values()):
        if max_workers != 1:
            print(f"[Config] local_qwen_alpha detected -> forcing max_workers=1 (was {max_workers}).")
        max_workers = 1

    repo_root = Path(__file__).resolve().parents[1]
    local_lr_pt = args.local_lr_pt
    if not os.path.isabs(local_lr_pt):
        local_lr_pt = str(repo_root / local_lr_pt)

    local_model_path = args.local_model_path
    if not os.path.isabs(local_model_path):
        local_model_path = str(repo_root / local_model_path)

    # --- Prepare Tasks ---
    tasks = []
    platform_key_counters = {}

    # [NEW] Global counter for visual positioning
    # Assuming standard terminal height, we reset if it gets too large?
    # For now, just increment.
    global_task_counter = 0

    for model_name in args.models:
        target_platform = model_platform_map[model_name]

        if target_platform not in platform_key_counters:
            platform_key_counters[target_platform] = 0

        for v in args.variances:
            # [修改] 兼容两种命名格式
            # 1. 尝试旧格式 (自动生成的方差分布): citizens_var0.1.json
            agent_file_var = f"agent_initialization/citizens_var{v}.json"
            # 2. 尝试新格式 (CSV读取的Persona): citizens_msg_07.json
            agent_file_label = f"agent_initialization/citizens_{v}.json"

            if Path(agent_file_var).exists():
                agent_file = agent_file_var
            elif Path(agent_file_label).exists():
                agent_file = agent_file_label
            else:
                print(f"[Error] Agent file for '{v}' not found. Checked: {agent_file_var} and {agent_file_label}")
                continue

            for cond in args.conditions:
                for seed in seed_values:
                    for alpha in alpha_values:
                        current_key_idx = platform_key_counters[target_platform]
                        platform_key_counters[target_platform] += 1

                        tasks.append({
                            'config': config,
                            'model': model_name,
                            'platform': target_platform,
                            'condition': cond,
                            'variance': v,
                            'agent_file': agent_file,
                            'seed': int(seed),
                            'out_dir': experiment_root,
                            'key_idx': current_key_idx,
                            'task_id': global_task_counter,  # [NEW]
                            # Local resident model params (used only when platform == local_qwen_alpha)
                            'alpha': float(alpha),
                            'alpha_label': format_alpha_label(alpha),
                            'local_model_path': local_model_path,
                            'local_lr_pt': local_lr_pt,
                            'nz_threshold': float(args.nz_threshold),
                            'local_device': args.local_device,
                            'local_generate_max_new_tokens': int(args.local_max_new_tokens),
                            'local_generate_temperature': float(args.local_temperature),
                            'local_generate_top_k': int(args.local_top_k),
                            'local_generate_top_p': float(args.local_top_p),
                            'local_generate_use_cache': bool(args.local_use_cache),
                            'monitor_readouts': bool(args.monitor_readouts),
                            'a1_spec_path': str(args.a1_spec_path),
                            'a2_spec_path': str(args.a2_spec_path),
                            'max_agents': int(args.max_agents) if args.max_agents is not None else None,
                        })
                        global_task_counter += 1

    if not tasks:
        print("No valid tasks generated. Exiting.")
        exit(0)

    print(f"\nGenerated {len(tasks)} tasks. Running with max_workers={max_workers}...\n")
    print(f"Monitor progress below (Each bar represents one experiment):\n")

    experiment_records = []

    # --- Parallel Execution ---
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_simulation, t) for t in tasks]

        for future in as_completed(futures):
            result = future.result()
            if result:
                experiment_records.append(result)

    if not experiment_records:
        print("All simulations failed.")
        exit(1)

    # --- LLM Judge ---
    if args.skip_llm_judge:
        print(f"\n" + "=" * 50)
        print("Skipping LLM Judge Analysis (--skip_llm_judge)")
        print("=" * 50)
    else:
        print(f"\n" + "=" * 50)
        print(f"Starting LLM Judge Analysis")
        print("=" * 50)

        judge_model = config['analysis']['llm_judge_model']
        judge_platform = config['analysis']['judge_platform']

        if judge_platform not in constant.API_KEY_MAP:
            raise ValueError(f"Judge Platform {judge_platform} not defined.")

        # Using None key to auto-load
        analyzer = AltruismAnalyzer(judge_model, judge_platform, None)

        for rec in experiment_records:
            print(f"Analyzing {rec['label']}...")
            count = analyzer.analyze(rec['path'], rec['convergence_step'])
            print(f"  -> Confirmed Altruistic Lose-Lose: {count}")

    # --- Report ---
    print(f"\nGenerating Report...")
    report_path = experiment_root / "Summary_Report.md"
    generate_report_and_plots(experiment_records, config, str(report_path))

    print(f"\nPipeline Completed. Results: {experiment_root}")


if __name__ == "__main__":
    main()