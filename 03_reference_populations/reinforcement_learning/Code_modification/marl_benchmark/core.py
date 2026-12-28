"""Sequential 225-resident city and parameter-sharing independent Q learner.

Training reward is the acting resident's immediate post-decision utility only.
Its Bellman successor is that SAME resident's next turn, after intervening moves.
No collective reward, forced reassignment, or invented communication channel.
"""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

N, Q, H = 225, 9, 50
U = np.where(np.arange(H+1)/H <= .5, 2*np.arange(H+1)/H, 1.5-np.arange(H+1)/H)
EYE = np.eye(Q, dtype=np.float32)
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate_city(rng):
    """Var0.7 family, with exact population and non-empty capacity constraints."""
    density = np.clip(rng.normal(.5, .35, Q), 0, 1)
    if density.mean() == 0:
        density[:] = .5
    density = np.clip(density*.5/density.mean(), 0, 1)
    pop = np.clip(np.rint(density*H).astype(int), 1, H)
    while pop.sum() != N:
        direction = 1 if pop.sum() < N else -1
        eligible = np.flatnonzero(pop < H if direction == 1 else pop > 1)
        pop[rng.choice(eligible)] += direction
    loc = np.repeat(np.arange(Q), pop)
    rng.shuffle(loc)
    return loc.astype(np.int64), pop.astype(np.int64)


def observe(pop, loc, agent, remaining=10):
    b = np.arange(len(pop))
    origin = loc[b, agent]
    x = np.concatenate([pop.astype(np.float32)/H, EYE[origin],
                        np.full((len(pop),1),remaining/10,dtype=np.float32)], axis=1)
    valid = pop < H
    valid[b, origin] = True
    return x, valid


def move(pop, loc, agent, action):
    b = np.arange(len(pop))
    origin = loc[b, agent].copy()
    if not np.all((action == origin) | (pop[b, action] < H)):
        raise ValueError('Illegal capacity-constrained action')
    pop[b, origin] -= 1
    pop[b, action] += 1
    loc[b, agent] = action
    return U[pop[b, action]].astype(np.float32)


def macro(pop):
    pop = np.asarray(pop, dtype=int)
    assert pop.shape == (Q,) and pop.sum() == N and pop.min() >= 0 and pop.max() <= H
    welfare = float(pop @ U[pop])
    return dict(poa=welfare/N, gpop=float(np.abs(pop[:, None]-pop).sum()/(2*Q*N)),
                welfare=welfare, optimal_welfare=float(N), populations=pop.tolist())


def candidates(pop, origin):
    welfare = float(pop @ U[pop])
    own = float(U[pop[origin]])
    result = []
    for target in range(Q):
        if target != origin and pop[target] >= H:
            continue
        post = pop.copy()
        post[origin] -= 1
        post[target] += 1
        result.append(dict(target=str(target), delta_self=float(U[post[target]])-own,
                           delta_system=float(post @ U[post])-welfare))
    return result


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Identical blocks share one action scorer. Explicit payoff calculations
        # are also supplied to the original LLM task; the reward remains private.
        self.net = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 32),
                                 nn.ReLU(), nn.Linear(32, 1))

    @staticmethod
    def utilities(pop):
        density=pop/50
        return torch.where(density<=.5,2*density,1.5-density)

    def features(self,x):
        population=torch.round(x[:,:9]*50)
        stay=x[:,9:18]
        origin=(population*stay).sum(dim=1,keepdim=True)
        destination=population
        post_destination=destination+1-stay
        own_before=self.utilities(origin).expand(-1,9)
        own_after=self.utilities(post_destination)
        loss=(origin-1)*self.utilities(origin-1)-origin*self.utilities(origin)
        gain=(destination+1)*self.utilities(destination+1)-destination*self.utilities(destination)
        delta_system=(loss+gain)*(1-stay)
        global_sorted=x[:,:9].sort(dim=1).values[:,None,:].expand(-1,9,-1)
        local=torch.stack([origin.expand(-1,9)/50,destination/50,stay,own_before,
                           own_after,delta_system/2,x[:,-1,None].expand(-1,9)],dim=2)
        return torch.cat([global_sorted,local],dim=2)

    def forward(self, x):
        f=self.features(x)
        # The task supplies exact immediate payoffs. Learn only continuation
        # utility; on the last turn Q equals the known private payoff exactly.
        remaining=(f[:,:,15]*10-1).clamp(min=0)
        continuation_bound=(1-.99**remaining)/.01
        return f[:,:,13]+.99*continuation_bound*torch.sigmoid(self.net(f).squeeze(-1))


def qvalues(net, x):
    with torch.no_grad():
        return net(torch.from_numpy(x)).numpy()


def choose(q, valid, mode, rng, epsilon=0, temperature=1):
    masked = np.where(valid, q, -np.inf)
    if mode == 'greedy':
        actions = masked.argmax(axis=1)
        probs = np.zeros_like(q, dtype=np.float64)
        probs[np.arange(len(q)), actions] = 1
    elif mode in ('softmax', 'random'):
        z = masked/temperature if mode == 'softmax' else np.where(valid, 0., -np.inf)
        z -= z.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(axis=1, keepdims=True)
        actions = (rng.random(len(q))[:, None] > probs.cumsum(axis=1)).sum(axis=1)
        actions = np.minimum(actions, Q-1)
    else:
        raise ValueError(mode)
    if epsilon:
        explore = rng.random(len(q)) < epsilon
        # Independent uniform draws over legal options only.
        random_actions = np.where(valid, rng.random(q.shape), -1).argmax(axis=1)
        actions = np.where(explore, random_actions, actions)
    assert np.all(valid[np.arange(len(q)), actions])
    return actions, probs


def orders(seeds, round_index):
    result = []
    for seed in seeds:
        order = list(range(N))
        random.Random(int(seed)+round_index).shuffle(order)
        result.append(order)
    return np.array(result)


def rollout(net, cities, seeds, rounds, mode='greedy', stop=True):
    """Batched evaluation; sequential inside each independent city."""
    loc = np.array(cities, dtype=np.int64).copy()
    pop = np.array([np.bincount(a, minlength=Q) for a in loc])
    rngs = [np.random.default_rng(9_000_000+int(s)) for s in seeds]
    active = np.ones(len(loc), dtype=bool)
    total_reward = np.zeros(len(loc))
    n_actions = np.zeros(len(loc), dtype=int)
    histories = [[] for _ in loc]
    stays = [[] for _ in loc]
    for rnd in range(rounds):
        order = orders(seeds, rnd)
        round_stays = np.zeros(len(loc), dtype=int)
        for turn in range(N):
            idx = np.flatnonzero(active)
            if not len(idx):
                break
            agent = order[idx, turn]
            x, valid = observe(pop[idx], loc[idx], agent, remaining=rounds-rnd)
            q = qvalues(net, x)
            actions = np.array([choose(q[j:j+1], valid[j:j+1], mode, rngs[i])[0][0]
                                for j, i in enumerate(idx)])
            origin = loc[idx, agent].copy()
            p, l = pop[idx].copy(), loc[idx].copy()
            r = move(p, l, agent, actions)
            pop[idx], loc[idx] = p, l
            round_stays[idx] += actions == origin
            total_reward[idx] += r
            n_actions[idx] += 1
        for i in np.flatnonzero(active):
            histories[i].append(macro(pop[i]))
            stays[i].append(int(round_stays[i]))
            if stop and len(stays[i]) >= 3 and min(stays[i][-3:]) >= .9*N:
                active[i] = False
        if not active.any():
            break
    return [dict(mean_private_reward=float(total_reward[i]/n_actions[i]),
                 endpoint=(histories[i][-3] if stop and len(stays[i]) >= 3 and min(stays[i][-3:]) >= .9*N else histories[i][-1]),
                 final=histories[i][-1], rounds=len(histories[i]), stay_counts=stays[i])
            for i in range(len(loc))]


def prepare_test_states():
    manifest_path = ROOT/'Code_modification/social_choice_export/conditional_probability_results.json'
    source = json.loads(manifest_path.read_text())
    runs = sorted([r for r in source['runs'] if r['model_key'] == 'qwen3-8b' and r['condition'] == 'Absent'],
                  key=lambda r: r['seed'])
    assert [r['seed'] for r in runs] == list(range(42, 53))
    cases = []
    for r in runs:
        path = ROOT/r['source']/'trajectories'
        records = sorted([json.loads(p.read_text()) for p in path.glob('*.json')],
                         key=lambda x: int(x['agent_profile']['agent_id'][1:]))
        ids = [t['agent_profile']['agent_id'] for t in records]
        loc = [int(min(t['migration_history'], key=lambda h: h['step'])['from_block']) for t in records]
        assert len(loc) == len(set(ids)) == N
        pop = np.bincount(loc, minlength=Q)
        assert pop.max() <= H
        cases.append(dict(seed=r['seed'], source=r['source'], source_sha256=r['source_sha256'],
                          agent_ids=ids, locations=loc, initial_macro=macro(pop)))
    result = dict(description='Initial resident locations reconstructed before each resident ever moves; no forced reassignment in LLM source.',
                  cases=cases, source_manifest_sha256=sha(manifest_path))
    result['unique_initial_population_vectors'] = len({tuple(c['initial_macro']['populations']) for c in cases})
    result['unique_initial_resident_maps'] = len({tuple(c['locations']) for c in cases})
    result['generalization_cases'] = []
    for seed in range(200000, 200010):
        loc, pop = generate_city(np.random.default_rng(seed))
        result['generalization_cases'].append(dict(seed=seed, source='Fresh held-out generator', source_sha256=None,
            agent_ids=[f'R{i}' for i in range(N)], locations=loc.tolist(), initial_macro=macro(pop)))
    dump(HERE/'test_initial_states.json', result)
    return result
