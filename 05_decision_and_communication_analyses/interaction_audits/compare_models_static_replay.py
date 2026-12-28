"""Offline matched-scene altruistic uptake across no-board dynamic models.

Only pre-decision menus containing a strict altruistic option enter this analysis.
The script never reads credentials, calls model APIs, or modifies source data.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_qwen import EPS, category, menus

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'Code_modification/social_choice_experiment_complete/outputs'
RESPONSES = ROOT / 'Code_modification/model_api_responses/models'
OUT = HERE / 'all_models_no_board_static'
MODELS = {
    'deepseek-reasoner': 'DeepSeek-Reasoner',
    'gemini-2.5-pro': 'Gemini-2.5-Pro',
    'qwen3-8b': 'Qwen3-8B',
    'qwen3-32b': 'Qwen3-32B',
    'o3-mini': 'o3-mini',
    'glm-4.7': 'GLM-4.7',
    'claude-sonnet-4-6': 'Claude-Sonnet-4.6',
    'gpt-5.6-luna': 'GPT-5.6-Luna [dynamic GSD=2]',
}
COMPARABLE = tuple(m for m in MODELS if m != 'gpt-5.6-luna')
BOOTSTRAPS = 20000
RANDOM_SEED = 20261004


def dump_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            digest.update(block)
    return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=digest.hexdigest())


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    catalogue_path = EXP / 'all_scenes.jsonl'
    occurrences_path = EXP / 'opportunity_occurrences.jsonl'
    scenes = {}
    menu_audits = 0
    with catalogue_path.open() as f:
        for line in f:
            scene = json.loads(line)
            sid = scene['scene_id']
            assert sid not in scenes
            population = tuple(scene['populations'][str(i)] for i in range(9))
            origin = int(scene['origin'])
            payload = dict(populations={str(i): n for i, n in enumerate(population)}, origin=str(origin))
            assert hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == sid
            recomputed = {str(x['target']): dict(ds=x['ds'], du=x['du'], category=x['category']) for x in menus(population)[origin]}
            recomputed[str(origin)] = dict(ds=0., du=0., category='stay')
            catalogued = {str(x['target']): x for x in scene['menu']}
            assert catalogued.keys() == recomputed.keys()
            for target, value in recomputed.items():
                assert abs(value['ds'] - catalogued[target]['delta_self']) < 1e-7
                assert abs(value['du'] - catalogued[target]['delta_system']) < 1e-7
            assert scene['has_strict_altruism'] == any(x['category'] == 'altruistic' for x in recomputed.values())
            scenes[sid] = dict(populations=scene['populations'], origin=scene['origin'], menu=recomputed,
                               has_strict_altruism=scene['has_strict_altruism'])
            menu_audits += 1
    choices = {}
    response_paths = []
    for model in MODELS:
        path = RESPONSES / model / 'valid_choices.jsonl'
        response_paths.append(path)
        choices[model] = {}
        with path.open() as f:
            for line in f:
                response = json.loads(line)
                assert response['model'] == model
                sid, target = response['scene_id'], str(response['chosen'])
                assert sid not in choices[model] and sid in scenes and target in scenes[sid]['menu']
                choices[model][sid] = target
    common_valid = set.intersection(*(set(choices[m]) for m in COMPARABLE))
    common_strict = {sid for sid in common_valid if scenes[sid]['has_strict_altruism']}

    events, excluded_counter = [], Counter()
    historical_audits = 0
    with occurrences_path.open() as f:
        for line in f:
            occurrence = json.loads(line)
            if occurrence['source_condition'] != 'Absent' or not occurrence['has_strict_altruism']:
                continue
            model = occurrence['source_model']
            if model not in MODELS:
                excluded_counter[(model, 'first225' if int(occurrence['step']) == 0 else 'later')] += 1
                continue
            sid, seed = occurrence['scene_id'], int(occurrence['seed'])
            scene = scenes[sid]
            history = occurrence['historical_record']
            original_state = history['context'].get('true_block_state') or history['context']['options_considered']
            populations = {str(k): int(v['population']) for k, v in original_state.items()}
            assert populations == scene['populations'] and str(history['from_block']) == scene['origin']
            assert scene['has_strict_altruism']
            target = str(history['to_block'])
            assert target in scene['menu']
            dynamic = scene['menu'][target]
            scenario = history['context']['scenario_analysis']
            assert abs(dynamic['ds'] - (scenario['move']['individual_reward'] - scenario['stay']['individual_reward'])) < 1e-7
            assert abs(dynamic['du'] - (scenario['move']['system_total_reward'] - scenario['stay']['system_total_reward'])) < 1e-7
            static_target = choices[model].get(sid)
            static = scene['menu'][static_target] if static_target is not None else None
            gsd = int(occurrence['source_gsd'])
            assert gsd == (2 if model == 'gpt-5.6-luna' else 1)
            events.append(dict(model_id=model, model_label=MODELS[model], seed=seed, step=int(occurrence['step']),
                agent_id=occurrence['agent_id'], record_index=int(occurrence['record_index']), scene_id=sid,
                dynamic_gsd=gsd, static_gsd=1, comparison_class='gsd_mismatch' if gsd != 1 else 'same_version_gsd1',
                source=occurrence['source'], dynamic_target=target, static_target=static_target,
                dynamic_category=dynamic['category'], static_category=static['category'] if static else None,
                dynamic_A=dynamic['category']=='altruistic', static_A=static['category']=='altruistic' if static else None,
                dynamic_delta_self=dynamic['ds'], dynamic_delta_welfare=dynamic['du'],
                static_delta_self=static['ds'] if static else None, static_delta_welfare=static['du'] if static else None,
                static_response_available=static is not None, common_valid_7=sid in common_valid,
                paired_A_difference=int(dynamic['category']=='altruistic')-int(static['category']=='altruistic') if static else None,
                paired_welfare_difference=dynamic['du']-static['du'] if static else None,
                target_disagrees=target!=static_target if static else None,
                category_disagrees=dynamic['category']!=static['category'] if static else None))
            historical_audits += 1
    assert len({(r['model_id'],r['seed'],r['agent_id'],r['record_index']) for r in events}) == len(events)

    rng = np.random.default_rng(RANDOM_SEED)
    by_seed, comparisons = [], []
    for model in MODELS:
        model_events = [r for r in events if r['model_id'] == model]
        for window in ('first225', 'all_recorded'):
            eligible = [r for r in model_events if window == 'all_recorded' or r['step'] == 0]
            for response_set in ('own_valid', 'common_valid_7_models'):
                if model not in COMPARABLE and response_set != 'own_valid':
                    continue
                matched = [r for r in eligible if r['static_response_available'] and (response_set == 'own_valid' or r['common_valid_7'])]
                seed_rows = []
                for seed in sorted({r['seed'] for r in eligible}):
                    all_seed = [r for r in eligible if r['seed'] == seed]
                    rs = [r for r in matched if r['seed'] == seed]
                    n = len(rs)
                    seed_rows.append(dict(model_id=model, model_label=MODELS[model], window=window, response_set=response_set,
                        seed=seed, eligible_occurrences=len(all_seed), matched_occurrences=n,
                        unique_matched_scenes=len({r['scene_id'] for r in rs}),
                        dynamic_A_count=sum(r['dynamic_A'] for r in rs), static_A_count=sum(r['static_A'] for r in rs),
                        dynamic_uptake=float(np.mean([r['dynamic_A'] for r in rs])) if n else None,
                        static_uptake=float(np.mean([r['static_A'] for r in rs])) if n else None,
                        paired_gap=float(np.mean([r['paired_A_difference'] for r in rs])) if n else None,
                        paired_welfare_gap=float(np.mean([r['paired_welfare_difference'] for r in rs])) if n else None))
                contributing = [r for r in seed_rows if r['matched_occurrences']]
                gaps = np.asarray([r['paired_gap'] for r in contributing], dtype=float)
                nseeds = len(contributing)
                if nseeds >= 2:
                    sampled = gaps[rng.integers(0,nseeds,size=(BOOTSTRAPS,nseeds))].mean(axis=1)
                    low, high = map(float,np.percentile(sampled,[2.5,97.5]))
                    loo = [(float(gaps.sum())-r['paired_gap'])/(nseeds-1) for r in contributing]
                else:
                    low, high, loo = None, None, []
                for r in seed_rows:
                    r['leave_this_seed_out_gap'] = (float(gaps.sum())-r['paired_gap'])/(nseeds-1) if nseeds>=2 and r['paired_gap'] is not None else None
                by_seed.extend(seed_rows)
                scene_groups = defaultdict(list)
                for r in matched:
                    scene_groups[r['scene_id']].append(r)
                unique_dynamic = float(np.mean([np.mean([r['dynamic_A'] for r in rs]) for rs in scene_groups.values()]))
                unique_static = float(np.mean([rs[0]['static_A'] for rs in scene_groups.values()]))
                baseline_ids = [sid for sid in choices[model] if scenes[sid]['has_strict_altruism'] and
                                (response_set == 'own_valid' or sid in common_valid)]
                global_count = sum(scenes[sid]['menu'][choices[model][sid]]['category']=='altruistic' for sid in baseline_ids)
                global_uptake = global_count/len(baseline_ids)
                pooled_dynamic = float(np.mean([r['dynamic_A'] for r in matched]))
                pooled_static = float(np.mean([r['static_A'] for r in matched]))
                pooled_gap = pooled_dynamic-pooled_static
                composition = pooled_static-global_uptake
                record = dict(model_id=model, model_label=MODELS[model],
                    comparison_class=model_events[0]['comparison_class'], dynamic_gsd=model_events[0]['dynamic_gsd'], static_gsd=1,
                    window=window, response_set=response_set, eligible_occurrences=len(eligible), matched_occurrences=len(matched),
                    missing_responses=sum(not r['static_response_available'] for r in eligible),
                    excluded_by_common_set=sum(r['static_response_available'] and not r['common_valid_7'] for r in eligible) if response_set != 'own_valid' else 0,
                    coverage_fraction=len(matched)/len(eligible), seeds_total=len(seed_rows), seeds_contributing=nseeds,
                    unique_matched_scenes=len(scene_groups), dynamic_A_count=sum(r['dynamic_A'] for r in matched),
                    static_A_count=sum(r['static_A'] for r in matched), pooled_dynamic_uptake=pooled_dynamic,
                    pooled_static_uptake=pooled_static, pooled_paired_gap=pooled_gap,
                    seed_mean_dynamic_uptake=float(np.mean([r['dynamic_uptake'] for r in contributing])),
                    seed_mean_static_uptake=float(np.mean([r['static_uptake'] for r in contributing])),
                    seed_mean_paired_gap=float(gaps.mean()), seed_gap_ci_low=low, seed_gap_ci_high=high,
                    seed_gap_loo_min=min(loo) if loo else None, seed_gap_loo_max=max(loo) if loo else None,
                    seeds_positive_gap=int(sum(x>EPS for x in gaps)), seeds_negative_gap=int(sum(x < -EPS for x in gaps)), seeds_zero_gap=int(sum(abs(x)<=EPS for x in gaps)),
                    unique_scene_dynamic_uptake=unique_dynamic, unique_scene_static_uptake=unique_static,
                    unique_scene_paired_gap=unique_dynamic-unique_static,
                    global_static_strict_scenes=len(baseline_ids), global_static_A_count=global_count,
                    global_static_uptake=global_uptake, composition_gap=composition, total_gap_vs_global_static=pooled_dynamic-global_uptake,
                    pooled_dynamic_mean_delta_welfare=float(np.mean([r['dynamic_delta_welfare'] for r in matched])),
                    pooled_static_mean_delta_welfare=float(np.mean([r['static_delta_welfare'] for r in matched])),
                    pooled_welfare_gap=float(np.mean([r['paired_welfare_difference'] for r in matched])),
                    seed_mean_welfare_gap=float(np.mean([r['paired_welfare_gap'] for r in contributing])),
                    target_disagreements=sum(r['target_disagrees'] for r in matched), category_disagreements=sum(r['category_disagrees'] for r in matched))
                assert abs(record['total_gap_vs_global_static']-(composition+pooled_gap))<1e-12
                comparisons.append(record)
    exclusions = [
        dict(model_id='qwen2.5-32b-instruct',reason='No static response dataset for this model version.',
             eligible_first225=excluded_counter[('qwen2.5-32b-instruct','first225')],eligible_all=sum(v for (m,w),v in excluded_counter.items() if m=='qwen2.5-32b-instruct')),
        dict(model_id='claude-opus-4-8',reason='Dynamic Opus4.8 and static Opus4.6 are different model versions; no pairing.',
             eligible_first225=excluded_counter[('claude-opus-4-8','first225')],eligible_all=sum(v for (m,w),v in excluded_counter.items() if m=='claude-opus-4-8')),
        dict(model_id='gpt-5.6-terra',reason='No raw dynamic trajectory decisions in the supplied occurrence dataset; macro-only baseline cannot be paired.'),
    ]
    definitions = dict(
        estimand='Conditional costly altruistic uptake on identical observed no-board actor-state menus: C_A=P(dynamic chooses A|A available)-P(saved static chooses A|same A-available dynamic occurrences).',
        strict_A='delta_self<-1e-9 and delta_total_welfare>1e-9, relative to staying. Stay and zero-boundary choices remain in the denominator when the menu contains an A option.',
        primary='step0 of original trajectories: the first225 activations per seed. opportunity_occurrences is already menu-selected, so matched counts are EXPOSED decisions, not all225 activations. Availability is determined before either choice.',
        secondary='All recorded A-exposed decisions; repeated late states and differing stopping rules can substantially change occurrence weights.',
        matching='Exact labelled population vector plus origin SHA256 scene ID. No block symmetry reduction. Full legal menus and all ds/du values independently recomputed; original scene and logged chosen-action payoff checked.',
        missing='A missing static response excludes that occurrence from BOTH paired rates. Report eligible, matched, unique-scene, missing-response counts. No successful response is interpreted as a randomized missingness mechanism.',
        version='Seven same-version GSD1 models are primary comparable pairs. Luna dynamic GSD2 vs static GSD1 is separate, not a controlled context comparison. Opus4.8 is never paired to4.6; Qwen2.5 lacks static data; Terra lacks raw dynamic data.',
        pooled='Equal weight per matched observed occurrence; static responses may be reused many times. These occurrences are not independent static trials.',
        equal_seed='Compute both conditional rates and their paired difference within each seed, then average seeds equally. Per-seed exposed denominators differ.',
        bootstrap='95% percentile CI of equal-seed mean paired gap from20000 whole-seed resamples, fixed RNG20261004. Conditional on the saved static response set, not uncertainty in static output distribution. n=1 has no interval. Very small seed counts limit inference.',
        leave_one_out='Recompute equal-seed mean gap after dropping each seed, retaining fixed observed static choices. Report min/max; n=1 unavailable.',
        equal_scene='Average historical dynamic A outcomes within each matched scene, compare its single static A indicator, then weight unique scenes equally within model/window.',
        composition='Pooled dynamic-global static uptake=(reweighted same-scene static-global static uptake)+(pooled dynamic-reweighted static). Global static baseline includes that model valid responses on all A-available catalogue scenes, or the same common-valid subset for sensitivity. This is descriptive, not causal mediation.',
        common_valid='Intersection of saved valid scene IDs across the seven comparable GSD1 models. Sensitivity removes any event whose scene lacks a valid response for ANY of those seven, as well as model-own missing responses. Luna is excluded from this sensitivity.',
        welfare='Immediate total welfare increment under each chosen action in the same fixed state; not a simulated future path, final-welfare effect, or cascade multiplier.',
        causal='Differences may reflect history/context, prompt or model/backend changes, sampling, and other run settings. One static choice per scene is not a response distribution; the paired comparison alone does not identify the causal effect of social history.',
        scope='No-board dynamic decisions only. Static catalogue combines states originating in different models and board conditions, but saved static prompts use empty recent decisions and no message board.',
    )
    provenance = [fingerprint(path) for path in [catalogue_path, occurrences_path] + response_paths]
    result = dict(comparisons=comparisons, exclusions=exclusions, definitions=definitions, provenance=provenance,
        audit=dict(catalogue_scenes=len(scenes), independently_recomputed_full_menus=menu_audits,
            historical_chosen_payoff_checks=historical_audits, included_exposed_occurrences=len(events),
            common_valid_7_scenes=len(common_valid), common_valid_7_strict_scenes=len(common_strict),
            static_valid_counts={m:len(cs) for m,cs in choices.items()}, all_decomposition_identities_pass=True,
            primary_no_board_only=True, bootstrap_draws=BOOTSTRAPS, bootstrap_rng_seed=RANDOM_SEED))
    dump_csv(OUT/'events.csv',events)
    dump_csv(OUT/'by_seed.csv',by_seed)
    dump_csv(OUT/'comparison_summary.csv',comparisons)
    (OUT/'comparison_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(dict(audit=result['audit'],primary=[r for r in comparisons if r['window']=='first225' and r['response_set']=='own_valid']),indent=2))


if __name__ == '__main__':
    main()
