"""Sequential city runner. Concordia supplies persona and memory; the city applies moves."""

import json
import copy
import random
import shutil
from agents.components import big_five_text, build_agent, normalize_big_five
from experiments.audit import label_altruism
from environment.city import City
from environment.grid import Grid
from environment.payoff import collective_reward, optimal_reward
from experiments.context import DEFAULT_LIMITS
from experiments.fingerprint import protocol_fingerprint
from experiments.flows import DecisionHalt, advance_decision
from experiments.paths import project_root
from experiments.store import RunStore
from observation.view import build_packet

FINISHED = {"executed_move", "executed_stay", "rejected_illegal", "counterfactual"}


def _agent_sort_key(agent_id):
    digits = "".join((char for char in agent_id if char.isdigit()))
    return int(digits) if digits else agent_id


def personality_for(spec, agent_id):
    personality = spec["personality"]
    if personality.get("assignment") == "by_agent":
        if agent_id not in personality.get("by_agent", {}):
            raise ValueError(f"Missing personality for {agent_id}")
        assigned = personality["by_agent"][agent_id]
        if isinstance(assigned, dict):
            return (
                big_five_text(assigned["big_five"])
                if "big_five" in assigned
                else assigned.get("text", "")
            )
        return str(assigned)
    if personality.get("big_five"):
        if personality.get("assignment", "shared") != "shared":
            raise ValueError("Use by_agent entries for individual Big Five profiles")
        return big_five_text(normalize_big_five(personality["big_five"]))
    mode = personality.get("assignment", "none")
    if mode == "none":
        return ""
    if mode == "shared":
        return personality.get("text", "")
    if mode == "by_agent":
        return personality.get("by_agent", {}).get(agent_id, "")
    raise ValueError(f"Unknown personality assignment {mode}")


def plan_jobs(city, spec):
    jobs = []
    flows = list(spec["flows"])
    if spec.get("apply_moves") and len(flows) != 1:
        raise ValueError("Applying moves while changing the decision flow confounds the comparison")
    for step in range(int(spec.get("max_steps", 1))):
        order = list(city.locations)
        if spec.get("fixed_order"):
            order.sort(key=_agent_sort_key)
        else:
            random.Random(int(spec.get("seeds", {}).get("order", spec["seed"])) + step).shuffle(
                order
            )
        limit = spec.get("max_agents")
        if limit is not None:
            order = order[: int(limit)]
        for agent_id in order:
            for flow in flows:
                jobs.append(
                    {
                        "action_id": f"s{step}_{agent_id}_{flow}",
                        "step": step,
                        "agent_id": agent_id,
                        "flow": flow,
                    }
                )
    return jobs


def make_city(spec):
    layout = spec["layout"]
    seeds = spec.get("seeds", {})
    if "populations" in layout:
        counts = layout["populations"]
        if any((type(n) is not int or n < 0 for n in counts)) or not sum(counts):
            raise ValueError("Populations must be nonnegative integers with positive total")
        if len(counts) != layout.get("num_blocks", len(counts)):
            raise ValueError("num_blocks and populations disagree")
        pops = {str(i): n for (i, n) in enumerate(counts)}
    else:
        initial_layout = City.from_layout(
            layout["kind"],
            int(seeds.get("layout", spec["seed"])),
            layout.get("capacity", 50),
            layout.get("utility_m", 0.5),
            gear=layout.get("gear"),
            gears=layout.get("gears", 5),
        )
        if not seeds:
            initial_layout.utility_kind = layout.get("utility_kind", "paper")
            return initial_layout
        pops = initial_layout.populations
    locations = [bid for (bid, count) in pops.items() for _ in range(count)]
    random.Random(int(seeds.get("assignment", spec["seed"]))).shuffle(locations)
    return City(
        pops,
        {f"R{i}": bid for (i, bid) in enumerate(locations)},
        layout.get("capacity", 50),
        layout.get("utility_m", 0.5),
        layout.get("utility_kind", "paper"),
    )


def feedback_note(record):
    """Only facts visible at this action; never serialize the hidden true menu."""
    execution = record["execution"]
    card = record["observation"]["option_cards"].get(str(execution["target"]), {})
    note = {
        "action_id": record["action_id"],
        "round": record["step"],
        "from": execution["origin"],
        "choice": execution["target"],
        "status": execution["status"],
    }
    for key in ("d_self", "d_others", "d_collective"):
        if isinstance(card.get(key), (float, int)) and execution.get("executed"):
            note[key] = execution[key]
    if execution.get("executed"):
        from experiments.experience import add_experienced_self

        add_experienced_self(note, record)
    return "OBS " + json.dumps(note, ensure_ascii=False, sort_keys=True)


def _apply_or_preview(city, record, apply_moves):
    agent_id = record["agent_id"]
    target = record["final_move"]
    if not apply_moves:
        preview = city.preview(agent_id, target)
        before = city.fingerprint()
        if preview is None:
            record["execution"] = {
                "status": "rejected_illegal",
                "executed": False,
                "voluntary_stay": False,
                "origin": city.locations[agent_id],
                "target": target,
                "before": before,
                "after": before,
                "tradeoff": None,
            }
            record["status"] = "rejected_illegal"
            record["final_payoff_source"] = "code"
        else:
            record["execution"] = {
                "status": "counterfactual",
                "executed": False,
                "voluntary_stay": preview["target"] == preview["origin"],
                "origin": preview["origin"],
                "target": preview["target"],
                "before": before,
                "after": before,
                "tradeoff": preview["tradeoff"],
                "self_direction": preview["self_direction"],
                "others_direction": preview["others_direction"],
                "collective_direction": preview["collective_direction"],
                "d_self": preview["d_self"],
                "d_others": preview["d_others"],
                "d_collective": preview["d_collective"],
            }
            record["status"] = "counterfactual"
            record["final_payoff_source"] = "code"
        return record
    record["status"] = "pending_execution"
    record["expected_before"] = city.fingerprint()
    return record


def _commit_execution(city, record):
    current = city.fingerprint()
    expected = record.get("expected_before")
    if record.get("execution") and record["status"] in FINISHED:
        return record
    if expected is not None and current != expected:
        saved_after = (record.get("execution") or {}).get("after")
        if saved_after == current:
            record["status"] = record["execution"]["status"]
            return record
        raise RuntimeError(f"City state does not match action {record['action_id']}")
    outcome = city.execute(record["agent_id"], record["final_move"])
    record["execution"] = outcome
    record["status"] = outcome["status"]
    record["final_payoff_source"] = "code"
    return record


def write_snapshot(store):
    destination = store.root / "snapshot"
    if destination.exists():
        return
    root = project_root()
    for name in ("src", "prompts", "configs", "scripts", "tests"):
        source = root / name
        if source.exists():
            shutil.copytree(
                source, destination / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
    for name in ("pyproject.toml", "requirements.txt", "README.md"):
        source = root / name
        if source.exists():
            shutil.copy2(source, destination / name)
    versions = {"python": None, "concordia": None}
    try:
        import platform

        versions["python"] = platform.python_version()
    except Exception:
        pass
    try:
        from importlib.metadata import distributions, version

        versions["concordia"] = version("gdm-concordia")
        freeze = "".join(
            sorted((f"{dist.metadata['Name']}=={dist.version}\n" for dist in distributions()))
        )
        (destination / "requirements.freeze.txt").write_text(freeze, encoding="utf-8")
    except Exception as exc:
        versions["concordia"] = versions.get("concordia") or "not-installed"
        versions["freeze_error"] = type(exc).__name__
    store.save_named("snapshot/versions.json", versions)


def run_experiment(spec, output_dir, model=None, *, resume=False, use_concordia=True, city=None):
    spec = copy.deepcopy(spec)
    from experiments.validation import validate_research

    validate_research(spec)
    store = RunStore(output_dir)
    if resume:
        manifest = store.load_named("manifest.json")
        if manifest is None:
            raise FileNotFoundError(f"No manifest in {output_dir}")
        spec = manifest["spec"]
    elif any((path.name != "actions" for path in store.root.iterdir())) and store.load_named(
        "manifest.json"
    ):
        raise FileExistsError(f"{output_dir} already has a run. Resume it or use a new directory.")
    if city is None or resume:
        if resume and manifest.get("initial_city"):
            initial = manifest["initial_city"]
            city = City(
                initial["populations"],
                initial["locations"],
                initial["capacity"],
                initial["utility_m"],
                initial["utility_kind"],
            )
        else:
            city = make_city(spec)
    initial_city = dict(
        city.fingerprint(),
        capacity=city.capacity,
        utility_m=city.utility_m,
        utility_kind=city.utility_kind,
    )
    grid = Grid(len(city.populations))
    from observation.research_board import ResearchBoard

    board = ResearchBoard(spec)
    checkpoint = store.load_named("checkpoint.json", {}) if resume else {}
    if checkpoint:
        city.restore(checkpoint["city"])
        board.restore(checkpoint.get("board", []))
    history = list(checkpoint.get("history", []))
    memories = dict(checkpoint.get("memories", {}))
    completed = set(checkpoint.get("completed_action_ids", []))
    if checkpoint and checkpoint.get("jobs"):
        jobs = checkpoint["jobs"]
    else:
        jobs = plan_jobs(city, spec)
    fingerprint = protocol_fingerprint(spec)
    if resume and manifest.get("protocol_fingerprint") not in (None, fingerprint):
        raise RuntimeError(
            "Protocol fingerprint does not match this code and config. Start a new run."
        )
    manifest = store.load_named("manifest.json") or {"spec": spec, "jobs": jobs}
    root_model = model
    if hasattr(root_model, "bind"):
        root_model.bind(initial_city)
    effective_model = (
        model.configuration() if hasattr(model, "configuration") else {"type": type(model).__name__}
    )
    if resume and manifest.get("effective_model", effective_model) != effective_model:
        raise RuntimeError("Actual model settings differ from the saved run")
    if not resume:
        manifest["protocol_fingerprint"] = fingerprint
        manifest["initial_city"] = initial_city
        manifest["effective_model"] = effective_model
    store.save_named("manifest.json", manifest)
    if not resume:
        write_snapshot(store)
    sampling = spec.get("sampling", {})
    halted = None
    rule = spec.get("convergence") or {}
    stay_streak = int(checkpoint.get("stay_streak", 0)) if checkpoint else 0
    round_stats = list(checkpoint.get("round_stats", [])) if checkpoint else []
    converged = bool(checkpoint.get("converged", False)) if checkpoint else False
    convergence_step = checkpoint.get("convergence_step") if checkpoint else None

    def persist():
        store.save_named(
            "checkpoint.json",
            {
                "city": city.fingerprint(),
                "board": board.state(),
                "history": history,
                "memories": memories,
                "completed_action_ids": sorted(completed),
                "jobs": jobs,
                "stay_streak": stay_streak,
                "round_stats": round_stats,
                "converged": converged,
                "convergence_step": convergence_step,
            },
        )

    def close_step(step):
        nonlocal stay_streak, converged, convergence_step
        if converged:
            return
        if any((row.get("step") == step for row in round_stats)):
            return
        upcoming = [
            item for item in jobs if item["action_id"] not in completed and item["step"] == step
        ]
        if upcoming:
            return
        step_jobs = [item for item in jobs if item["step"] == step]
        moved = 0
        stayed = 0
        for item in step_jobs:
            saved = store.load_action(item["action_id"]) or {}
            if saved.get("status") == "executed_move":
                moved += 1
            if saved.get("status") == "executed_stay":
                stayed += 1
        residents = len(step_jobs)
        stay_rate = stayed / residents if residents else 0.0
        full_round = residents == len(city.locations)
        if full_round and stay_rate + 1e-12 >= float(rule.get("stay_rate", 0.9)):
            stay_streak += 1
        else:
            stay_streak = 0
        populations = {bid: int(count) for (bid, count) in city.populations.items()}
        total = sum(populations.values()) or 1
        collective = collective_reward(
            populations, city.capacity, city.utility_m, city.utility_kind
        )
        optimum = optimal_reward(
            total, len(populations), city.capacity, city.utility_m, city.utility_kind
        )
        blocks = len(populations)
        gini = sum(
            (
                abs(populations[left] - populations[right])
                for left in populations
                for right in populations
            )
        ) / (2 * blocks * total)
        round_stats.append(
            {
                "step": step,
                "moved": moved,
                "voluntary_stays": stayed,
                "residents": residents,
                "stay_rate": stay_rate,
                "streak": stay_streak,
                "collective_reward": collective,
                "poa": collective / optimum if optimum > 0 else None,
                "optimal_reward": optimum,
                "per_capita_reward": collective / total,
                "population_gini": gini,
                "populations": populations,
            }
        )
        if rule and full_round and (stay_streak >= int(rule.get("rounds", 3))):
            converged = True
            convergence_step = step
        print(
            f"round {step} moved {moved}/{residents} stay_rate {stay_rate:.3f} streak {stay_streak}",
            flush=True,
        )

    for job in jobs:
        if converged:
            break
        action_id = job["action_id"]
        if action_id in completed:
            close_step(job["step"])
            if converged:
                break
            continue
        if board.enabled:
            from observation.research_board import prepare_epoch, PostingHalt

            try:
                prepare_epoch(
                    board, job["step"], city, spec, root_model, store, memories, personality_for
                )
            except PostingHalt as exc:
                halted = "posting_failure: " + str(exc)
                persist()
                break
        record = store.load_action(action_id) or {
            "action_id": action_id,
            "run_id": spec.get("name", store.root.name),
            "step": job["step"],
            "agent_id": job["agent_id"],
            "flow": job["flow"],
            "feedback": spec.get("feedback", "log_only"),
            "status": "in_progress",
            "calls": [],
            "format_errors": [],
            "prompts": [],
        }
        agent_id = job["agent_id"]
        model = root_model.for_agent(agent_id) if hasattr(root_model, "for_agent") else root_model
        active_sampling = (
            root_model.sampling_for(agent_id) if hasattr(root_model, "sampling_for") else sampling
        )
        delivered = board.deliver(city.locations[agent_id], grid, viewer_id=agent_id)
        record.setdefault(
            "model_key",
            root_model.key_for(agent_id) if hasattr(root_model, "key_for") else "default",
        )
        record.setdefault(
            "effective_model",
            model.configuration() if hasattr(model, "configuration") else effective_model,
        )
        record.setdefault("message_exposure", board.exposure_audit(delivered, city))
        packet = build_packet(
            city,
            grid,
            agent_id,
            spec["state_visibility"],
            delivered,
            history,
            personality_for(spec, agent_id),
            spec.get("guidance_id", "none"),
        )
        packet["prompt_version"] = "v6"
        packet["prompt_file"] = spec.get("prompt_file", "prompts/shared.txt")
        packet["goal"] = spec["goal"]
        if board.enabled:
            own_message = store.load_named(f"messages/s{job['step']}_{agent_id}.json", {})
            packet["own_communication"] = own_message.get("claim")
        packet["guidance_id"] = spec.get("guidance_id", "none")
        packet["board_enabled"] = board.enabled
        packet["board_policy"] = board.policy
        packet["personality"] = personality_for(spec, agent_id)
        packet["context_limits"] = spec.get("context_limits") or dict(DEFAULT_LIMITS)
        packet["show_best_to_model"] = bool(spec.get("show_best_to_model", False))
        packet["stage_max_tokens"] = spec.get("stage_max_tokens") or {}
        packet["intent_mode"] = spec.get("intent_mode", "agent")
        from experiments.randomness import derived_seed

        order = list(packet["option_cards"])
        random.Random(
            derived_seed(spec.get("seeds", {}).get("display", spec["seed"]), job["step"], agent_id)
        ).shuffle(order)
        packet["display_order"] = order
        packet["display_seed"] = spec.get("seeds", {}).get("display", spec["seed"])
        packet["step"] = job["step"]
        record.setdefault("state_before", city.fingerprint())
        record.setdefault("true_options", city.true_cards(city.locations[agent_id]))
        record.setdefault("observation", packet)
        packet = record["observation"]
        sampling_args = dict(
            temperature=active_sampling.get("temperature", 0.7),
            top_p=active_sampling.get("top_p", 0.9),
            max_tokens=active_sampling.get("max_tokens", 800),
            seed=active_sampling.get("seed"),
            network_attempts=active_sampling.get("network_attempts", 3),
            parse_attempts=active_sampling.get("parse_attempts", 3),
            pause=active_sampling.get("pause", 0),
        )
        try:
            if record.get("status") not in FINISHED | {"chosen", "pending_execution"}:
                if use_concordia:
                    holder = {}

                    def on_act(context, holder=holder, record=record, packet=packet):
                        advance_decision(
                            model,
                            packet,
                            record,
                            store,
                            memory_text=context.get("memory", ""),
                            personality_text=context.get("personality", ""),
                            goal_text=context["goal"],
                            **sampling_args,
                        )
                        holder["context"] = context
                        return record.get("final_move") or record.get("status", "")

                    agent = build_agent(
                        agent_id, packet["personality"], on_act, big_five=None, goal=packet["goal"]
                    )
                    if spec.get("apply_moves") and agent_id in memories:
                        agent.get_component("memory").set_state(memories[agent_id])
                    agent.act()
                    memories[agent_id] = agent.get_component("memory").get_state()
                    record["concordia_context_names"] = sorted((holder.get("context") or {}).keys())
                else:
                    advance_decision(
                        model,
                        packet,
                        record,
                        store,
                        memory_text="\n".join(memories.get(agent_id, {}).get("events", [])),
                        personality_text=packet["personality"],
                        goal_text=packet["goal"],
                        **sampling_args,
                    )
        except DecisionHalt as halted_decision:
            record = halted_decision.record
            store.save_action(record)
            halted = record["status"]
            persist()
            break
        if record.get("status") == "pending_execution":
            _commit_execution(city, record)
        elif record.get("status") == "chosen":
            _apply_or_preview(city, record, spec.get("apply_moves", False))
            store.save_action(record)
            if spec.get("apply_moves", False):
                _commit_execution(city, record)
        if record["status"] in FINISHED:
            execution = record.get("execution", {})
            if spec.get("apply_moves") and execution.get("executed"):
                current = city.fingerprint()
                if current == execution["before"]:
                    city.restore(execution["after"])
                elif current != execution["after"]:
                    raise RuntimeError("Saved action does not match checkpoint state")
            label_altruism(record)
            if spec.get("apply_moves"):
                events = list(memories.get(agent_id, {}).get("events", []))
                note = feedback_note(record)
                if note not in events:
                    events.append(note)
                limit = packet["context_limits"].get("personal_history", 3)
                memories[agent_id] = {"events": events[-limit:] if limit else []}
            if spec.get("apply_moves") and record["status"] == "executed_move":
                history.append(
                    {
                        "moved": True,
                        "from_block": record["execution"]["origin"],
                        "to_block": record["execution"]["target"],
                        "agent_id": agent_id,
                    }
                )
            completed.add(action_id)
            store.save_action(record)
            persist()
            if board.retention == "epoch":
                upcoming = [
                    item
                    for item in jobs
                    if item["action_id"] not in completed and item["step"] == job["step"]
                ]
                if not upcoming:
                    board.end_step()
                    persist()
            close_step(job["step"])
            persist()
            if converged:
                persist()
                break
        else:
            halted = record["status"]
            store.save_action(record)
            persist()
            break
    all_done = completed.issuperset((item["action_id"] for item in jobs))
    result = {
        "status": "completed" if halted is None and (converged or all_done) else "halted",
        "halt_reason": halted,
        "stop_reason": halted
        or ("stable_stop" if converged else "max_rounds" if all_done else "incomplete"),
        "completed": len(completed),
        "jobs": len(jobs),
        "converged": converged,
        "convergence_step": convergence_step,
        "rounds": round_stats,
        "output_dir": str(store.root),
    }
    store.save_named("run_status.json", result)
    return result
