import argparse
import json
import yaml
import constant
import logging
import copy
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.simulation.engine import SchellingSimulation
from src.analysis.llm_judge import AltruismAnalyzer
from src.analysis.visualizer import generate_report_and_plots
from src.experiment_mode import normalize_experiment_mode
from pathlib import Path
import os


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


def resolve_sweep_values(multi, singular, default):
    """Prefer plural CLI list; fall back to singular CLI; else default list."""
    if multi is not None:
        return list(multi)
    if singular is not None:
        return [singular]
    return list(default)


def find_agent_file(variance):
    agent_file_var = Path(f"agent_initialization/citizens_var{variance}.json")
    agent_file_label = Path(f"agent_initialization/citizens_{variance}.json")
    if agent_file_var.exists():
        return str(agent_file_var)
    if agent_file_label.exists():
        return str(agent_file_label)
    return None


def parse_run_folder_name(name):
    """Parse with_bbs_var0.7_visown_neutral / with_bbs_var0.7_visown_truthful / no_bbs_var0.7_gsd0."""
    import re
    m = re.fullmatch(
        r'(?P<bbs>with_bbs|no_bbs)_var(?P<var>[^_]+)'
        r'(?:_vis(?P<vis>all|neighborhood|own))?'
        r'(?:_gsd(?P<gsd>\d+))?'
        r'(?:_(?P<style>neutral|truthful))?',
        name,
    )
    if not m:
        return None
    return {
        'condition': m.group('bbs'),
        'variance': m.group('var'),
        'visibility': m.group('vis') or 'all',
        'gsd_level': int(m.group('gsd') or 1),
        'bbs_prompt_style': m.group('style') or 'explicit',
    }


def discover_resume_runs(resume_path):
    root = Path(resume_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"--resume path not found: {root}")
    if (root / "trajectories").exists():
        return [root]
    found = []
    for traj in sorted(root.glob("**/trajectories")):
        run_dir = traj.parent
        if parse_run_folder_name(run_dir.name):
            found.append(run_dir)
    return found


def infer_resume_parents(run_dir, resume_root):
    """Return (experiment_root, model_name, seed_or_none)."""
    model_dir = run_dir.parent
    model_name = model_dir.name
    parent = model_dir.parent
    seed = None
    if parent.name.startswith("seed") and parent.name[4:].isdigit():
        seed = int(parent.name[4:])
        experiment_root = parent.parent
    else:
        experiment_root = parent
    return experiment_root, model_name, seed


def run_single_simulation(task):
    """Worker function for ThreadPoolExecutor"""
    try:
        # Unpack task
        config = task['config']
        model = task['model']
        platform = task['platform']
        cond = task['condition']
        variance = task['variance']
        visibility = task['visibility']
        bbs_prompt_style = task['bbs_prompt_style']
        experiment_mode = task['experiment_mode']
        agent_file = task['agent_file']
        seed = task['seed']
        out_dir = task['out_dir']
        key_idx = task['key_idx']
        task_id = task['task_id']  # [NEW] Visual Slot ID

        gsd_level = task.get('gsd_level', 1)

        enable_bbs = (cond == 'with_bbs')

        # Log via print is messy in threads, rely on tqdm description
        # print(f"[Worker Start] {model} | {cond}...")

        sim = SchellingSimulation(
            config, model, platform, None,
            enable_bbs, f"var{variance}", seed,
            output_parent_dir=out_dir,
            key_start_index=key_idx,
            visual_slot_index=task_id,  # [NEW] Pass to engine
            visibility=visibility,
        )

        sim.load_agents(agent_file)
        start_step = 0
        if task.get('resume'):
            start_step = sim.restore_from_disk()
            print(f"[Resume] {model} {cond} vis={visibility}: next step {start_step} "
                  f"-> max_steps {config['simulation']['max_steps']}")
        res_path, conv_step = sim.run(start_step=start_step)

        final_step = conv_step if conv_step is not None else config['simulation']['max_steps']

        if experiment_mode == 'original':
            label = f"{model} ({cond}, Var {variance}, gsd{gsd_level}, seed{seed})"
        else:
            label = (
                f"{model} ({cond}, Var {variance}, vis={visibility}, "
                f"bbs_prompt={bbs_prompt_style}, seed{seed})"
            )
        return {
            "label": label,
            "path": str(res_path),
            "convergence_step": final_step,
            "seed": seed,
            "gsd_level": gsd_level if experiment_mode == 'original' else None,
        }
    except Exception as e:
        print(f"\n!!! Worker Failed: {task['model']} {task['condition']} "
              f"gsd={task.get('gsd_level')} seed={task.get('seed')} - Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    setup_logging()

    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=None, help="List of models")
    parser.add_argument('--platforms', nargs='+', help="Optional platform override")
    parser.add_argument('--conditions', nargs='+', default=None, help="Conditions")
    parser.add_argument('--variances', nargs='+', default=None, help="Variances")
    parser.add_argument(
        '--resume', default=None,
        help="Resume a finished run directory or an Experiments_* root. Writes into the same folders.",
    )
    parser.add_argument(
        '--extra-steps', type=int, default=None,
        help="With --resume: run this many additional epochs (e.g. 4 after a 1-step run -> steps 1..4).",
    )
    parser.add_argument(
        '--until-step', type=int, default=None,
        help="With --resume: exclusive end step index, i.e. max_steps. --extra-steps 4 after step 0 "
             "is the same as --until-step 5.",
    )
    parser.add_argument(
        '--max-steps', type=int, default=None,
        help="Override simulation.max_steps for a fresh run. Ignored if --until-step / --extra-steps is set.",
    )
    parser.add_argument(
        '--stop-condition', choices=['convergence', 'fixed_steps'], default=None,
        help="Override stop_condition. Resume defaults to fixed_steps so extra steps actually run.",
    )
    parser.add_argument(
        '--mode', default=None,
        help="Experiment mode: original (paper Schelling+BBS) or deception "
             "(visibility + structured posts + lie log). Default: config.yaml"
    )
    parser.add_argument(
        '--visibility', nargs='+', default=None,
        help="Deception-mode visibility: all, neighborhood, own. Ignored in original mode."
    )
    parser.add_argument(
        '--bbs-prompt-style', choices=['explicit', 'neutral', 'truthful'], default=None,
        help="Deception-mode BBS prompt: explicit permits misreporting; truthful requires observed truth; neutral adds neither rule. "
             "Default: config.yaml.",
    )
    parser.add_argument(
        '--seed', type=int, default=None,
        help="Single random seed. Prefer --seeds for sweeps. Default: config.yaml random_seed.",
    )
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=None,
        help="One or more random seeds to sweep in parallel with other axes.",
    )
    parser.add_argument(
        '--gsd-level', type=int, choices=[0, 1, 2], default=None,
        help="Original-mode GSD prompt level (0/1/2). Ignored in deception mode. Prefer --gsd-levels.",
    )
    parser.add_argument(
        '--gsd-levels', type=int, nargs='+', choices=[0, 1, 2], default=None,
        help="Original-mode GSD levels to sweep. Ignored in deception mode.",
    )
    parser.add_argument(
        '--skip-llm-judge', action='store_true',
        help="Skip altruistic lose-lose LLM judge analysis.",
    )
    parser.add_argument(
        '--enable-llm-judge', action='store_true',
        help="Force-enable altruistic lose-lose LLM judge analysis.",
    )
    args = parser.parse_args()

    if not os.path.exists("config.yaml"):
        print("Error: config.yaml not found.")
        exit(1)

    with open("config.yaml", 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if args.models is None and not args.resume:
        args.models = ['o1-mini']
    if args.conditions is None and not args.resume:
        args.conditions = ['no_bbs', 'with_bbs']
    if args.variances is None and not args.resume:
        args.variances = ['random']

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    suffix = config['simulation'].get('experiment_suffix', '')
    experiment_root = Path(f"Experiments_{timestamp}{suffix}")
    resume_runs = []
    if args.resume:
        try:
            resume_runs = discover_resume_runs(args.resume)
        except FileNotFoundError as e:
            print(f"[Error] {e}")
            exit(1)
        if not resume_runs:
            print(f"[Error] No resumable runs under {args.resume}")
            exit(1)
        experiment_root, _, _ = infer_resume_parents(resume_runs[0], Path(args.resume))
        print(f"[Resume] {len(resume_runs)} run(s) under {experiment_root}")
    else:
        experiment_root.mkdir(exist_ok=True)

    default_seed = int(config['simulation'].get('random_seed', 42))
    seeds = resolve_sweep_values(args.seeds, args.seed, [default_seed])
    seeds = [int(s) for s in seeds]
    print(f"[Config] random seeds = {seeds}")

    max_workers = config['simulation'].get('max_workers', 1)

    models_for_platform = args.models
    if args.resume and models_for_platform is None:
        models_for_platform = sorted({infer_resume_parents(p, Path(args.resume))[1] for p in resume_runs})
    try:
        model_platform_map = resolve_platforms(models_for_platform, args.platforms)
    except ValueError as e:
        print(f"[Error] {e}")
        exit(1)

    try:
        experiment_mode = normalize_experiment_mode(
            args.mode if args.mode is not None else config.get('simulation', {}).get('experiment_mode', 'deception')
        )
    except ValueError as e:
        print(f"[Error] {e}")
        exit(1)
    print(f"[Config] experiment_mode = {experiment_mode}")

    if experiment_mode == 'original':
        visibility_modes = ['all']
        if args.visibility:
            print("[Config] --visibility ignored in original mode (full observation).")
        if args.bbs_prompt_style is not None:
            print("[Config] --bbs-prompt-style ignored in original mode.")
        bbs_prompt_style = 'explicit'
        default_gsd = int(config.get('simulation', {}).get('gsd_level', 1))
        gsd_levels = resolve_sweep_values(args.gsd_levels, args.gsd_level, [default_gsd])
        gsd_levels = [int(x) for x in gsd_levels]
        bad_gsd = [g for g in gsd_levels if g not in (0, 1, 2)]
        if bad_gsd:
            print(f"[Error] GSD levels must be 0, 1, or 2. Got {bad_gsd}")
            exit(1)
        print(
            f"[Config] GSD levels = {gsd_levels} "
            f"(0=no social context, 1=basic awareness, 2=second-order reasoning)"
        )
    else:
        visibility_modes = args.visibility or [config['simulation'].get('visibility', 'all')]
        allowed_vis = {'all', 'neighborhood', 'own'}
        bad_vis = [v for v in visibility_modes if v not in allowed_vis]
        if bad_vis:
            print(f"[Error] Unknown visibility {bad_vis}. Allowed: {sorted(allowed_vis)}")
            exit(1)
        gsd_levels = [1]
        if args.gsd_level is not None or args.gsd_levels is not None:
            print("[Config] --gsd-level(s) ignored in deception mode.")
        bbs_prompt_style = (
            args.bbs_prompt_style
            or str(config['simulation'].get('bbs_prompt_style', 'explicit')).lower()
        )
        if bbs_prompt_style not in ('explicit', 'neutral', 'truthful'):
            print(
                f"[Error] Unknown BBS prompt style {bbs_prompt_style!r}. "
                "Allowed: explicit, neutral, truthful"
            )
            exit(1)
        print(f"[Config] bbs_prompt_style = {bbs_prompt_style}")

    if args.stop_condition:
        config['simulation']['stop_condition'] = args.stop_condition
    elif args.resume:
        config['simulation']['stop_condition'] = 'fixed_steps'
        print("[Resume] stop_condition defaulted to fixed_steps (pass --stop-condition convergence to keep it).")
    if args.max_steps is not None:
        config['simulation']['max_steps'] = int(args.max_steps)

    # --- Prepare Tasks ---
    tasks = []
    platform_key_counters = {}

    # [NEW] Global counter for visual positioning
    # Assuming standard terminal height, we reset if it gets too large?
    # For now, just increment.
    global_task_counter = 0

    if args.resume:
        allow_models = set(args.models) if args.models else None
        allow_vis = set(args.visibility) if args.visibility else None
        allow_cond = set(args.conditions) if args.conditions else None
        allow_var = set(str(v) for v in args.variances) if args.variances else None
        allow_style = args.bbs_prompt_style

        for run_dir in resume_runs:
            meta = parse_run_folder_name(run_dir.name)
            if not meta:
                continue
            out_dir, model_name, folder_seed = infer_resume_parents(run_dir, Path(args.resume))
            if allow_models and model_name not in allow_models:
                continue
            if allow_vis and meta['visibility'] not in allow_vis:
                continue
            if allow_cond and meta['condition'] not in allow_cond:
                continue
            if allow_var and str(meta['variance']) not in allow_var:
                continue
            if allow_style and meta['bbs_prompt_style'] != allow_style:
                continue
            if experiment_mode == 'original' and meta['visibility'] != 'all':
                continue
            if experiment_mode != 'original' and meta.get('gsd_level', 1) != 1 and '_gsd' in run_dir.name:
                continue

            seed = args.seed if args.seed is not None else (folder_seed if folder_seed is not None else default_seed)
            if args.seeds and seed not in seeds:
                continue
            agent_file = find_agent_file(meta['variance'])
            if not agent_file:
                print(f"[Error] Agent file for variance {meta['variance']} not found; skip {run_dir}")
                continue

            state_path = run_dir / "simulation_state.json"
            last_done = 0
            if state_path.exists():
                saved = json.loads(state_path.read_text(encoding='utf-8'))
                last_done = int(saved.get("last_completed_step", saved.get("convergence_step", 0)))
                if saved.get("random_seed") is not None and args.seed is None and not args.seeds:
                    seed = int(saved["random_seed"])
            else:
                counts_path = run_dir / "action_counts_with_steps.json"
                if counts_path.exists():
                    counts = json.loads(counts_path.read_text(encoding='utf-8'))
                    if counts:
                        last_done = max(int(s.get("step", 0)) for s in counts)

            if args.until_step is not None:
                until = int(args.until_step)
            elif args.extra_steps is not None:
                until = last_done + 1 + int(args.extra_steps)
            else:
                print("[Error] --resume requires --extra-steps N or --until-step N")
                exit(1)
            if until <= last_done + 1:
                print(f"[Resume] skip {run_dir.relative_to(out_dir)}: already at step {last_done}, until={until}")
                continue

            target_platform = model_platform_map[model_name]
            if target_platform not in platform_key_counters:
                platform_key_counters[target_platform] = 0
            current_key_idx = platform_key_counters[target_platform]
            platform_key_counters[target_platform] += 1

            task_config = copy.deepcopy(config)
            task_config['simulation']['visibility'] = meta['visibility']
            task_config['simulation']['experiment_mode'] = experiment_mode
            task_config['simulation']['random_seed'] = seed
            task_config['simulation']['gsd_level'] = meta['gsd_level']
            task_config['simulation']['bbs_prompt_style'] = meta['bbs_prompt_style']
            task_config['simulation']['max_steps'] = until

            tasks.append({
                'config': task_config,
                'model': model_name,
                'platform': target_platform,
                'condition': meta['condition'],
                'variance': meta['variance'],
                'visibility': meta['visibility'],
                'bbs_prompt_style': meta['bbs_prompt_style'],
                'experiment_mode': experiment_mode,
                'agent_file': agent_file,
                'seed': seed,
                'gsd_level': meta['gsd_level'],
                'out_dir': out_dir,
                'key_idx': current_key_idx,
                'task_id': global_task_counter % max(1, max_workers),
                'resume': True,
            })
            global_task_counter += 1
            print(
                f"[Resume] {model_name} {run_dir.name}: after step {last_done} "
                f"run through step {until - 1} (max_steps={until}, seed={seed})"
            )
    else:
        if args.extra_steps is not None or args.until_step is not None:
            print("[Error] --extra-steps / --until-step require --resume")
            exit(1)
        for model_name in args.models:
            target_platform = model_platform_map[model_name]

            if target_platform not in platform_key_counters:
                platform_key_counters[target_platform] = 0

            for v in args.variances:
                agent_file = find_agent_file(v)
                if not agent_file:
                    print(f"[Error] Agent file for '{v}' not found.")
                    continue

                for cond in args.conditions:
                    for vis in visibility_modes:
                        for gsd_level in gsd_levels:
                            for seed in seeds:
                                current_key_idx = platform_key_counters[target_platform]
                                platform_key_counters[target_platform] += 1

                                task_config = copy.deepcopy(config)
                                task_config['simulation']['visibility'] = vis
                                task_config['simulation']['experiment_mode'] = experiment_mode
                                task_config['simulation']['random_seed'] = seed
                                task_config['simulation']['gsd_level'] = gsd_level
                                task_config['simulation']['bbs_prompt_style'] = bbs_prompt_style

                                out_dir = experiment_root / f"seed{seed}" if len(seeds) > 1 else experiment_root

                                tasks.append({
                                    'config': task_config,
                                    'model': model_name,
                                    'platform': target_platform,
                                    'condition': cond,
                                    'variance': v,
                                    'visibility': vis,
                                    'bbs_prompt_style': bbs_prompt_style,
                                    'experiment_mode': experiment_mode,
                                    'agent_file': agent_file,
                                    'seed': seed,
                                    'gsd_level': gsd_level,
                                    'out_dir': out_dir,
                                    'key_idx': current_key_idx,
                                    'task_id': global_task_counter % max(1, max_workers),
                                })
                                global_task_counter += 1

    if not tasks:
        print("No valid tasks generated. Exiting.")
        exit(0)

    print(
        f"\nGenerated {len(tasks)} tasks "
        f"(models×conditions×variances×visibility×gsd×seeds). "
        f"Running with max_workers={max_workers}...\n"
    )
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

    # --- LLM Judge (optional) ---
    enable_judge = bool(config.get('analysis', {}).get('enable_llm_judge', True))
    if args.skip_llm_judge:
        enable_judge = False
    if args.enable_llm_judge:
        enable_judge = True

    if enable_judge:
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
    else:
        print("\n[Config] Skipping LLM Judge analysis (altruistic lose-lose).")

    # --- Report ---
    print(f"\nGenerating Report...")
    report_path = experiment_root / "Summary_Report.md"
    generate_report_and_plots(experiment_records, config, str(report_path))

    print(f"\nPipeline Completed. Results: {experiment_root}")


if __name__ == "__main__":
    main()
