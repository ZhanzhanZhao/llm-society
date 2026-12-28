"""Fresh independent training seeds; held-out private-reward checkpoint selection."""
import argparse
import json
import time
import platform
from pathlib import Path

import numpy as np
import torch
from core import N, Q, HERE, QNetwork, choose, dump, generate_city, move, observe, qvalues, rollout, sha


class Replay:
    def __init__(self, capacity, rng):
        self.capacity, self.rng, self.pos, self.n = capacity, rng, 0, 0
        self.x = np.zeros((capacity, 19), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.nx = np.zeros_like(self.x)
        self.valid = np.zeros((capacity, Q), bool)
        self.done = np.zeros(capacity, bool)

    def add(self, x, a, r, nx, valid, done):
        idx = (self.pos+np.arange(len(a))) % self.capacity
        self.x[idx], self.a[idx], self.r[idx] = x, a, r
        self.nx[idx], self.valid[idx], self.done[idx] = nx, valid, done
        self.pos = (self.pos+len(a)) % self.capacity
        self.n = min(self.capacity, self.n+len(a))

    def sample(self, n):
        ix = self.rng.integers(self.n, size=n)
        return [torch.from_numpy(a[ix]) for a in (self.x, self.a, self.r, self.nx, self.valid, self.done)]


def train(seed, cfg, out):
    if cfg['gamma'] != .99 or cfg['rounds'] != 10:
        raise ValueError('The payoff-informed network is specified for gamma=.99 and ten rounds.')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    replay_rng = np.random.default_rng(seed+10000)
    net, target = QNetwork(), QNetwork()
    target.load_state_dict(net.state_dict())
    optim = torch.optim.Adam(net.parameters(), lr=cfg['learning_rate'])
    replay = Replay(cfg['replay_capacity'], replay_rng)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out/'initial.pt')
    dev_seeds = list(range(100000, 100000+cfg['validation_cities']))
    dev = [generate_city(np.random.default_rng(s))[0] for s in dev_seeds]
    dump(out/'configuration.json', dict(training_seed=seed, protocol=cfg,
         versions=dict(torch=torch.__version__, numpy=np.__version__, python=platform.python_version()),
         source_sha256={p.name: sha(p) for p in HERE.glob('*.py')},
         validation_seeds=dev_seeds, validation_initial_locations=[x.tolist() for x in dev]))
    losses, history = [], []
    updates = ticks = transitions = 0
    best = None
    best_episode = None
    start = time.monotonic()

    def validate(episodes):
        nonlocal best, best_episode
        results = rollout(net, dev, dev_seeds, cfg['rounds'], stop=False)
        score = float(np.mean([r['mean_private_reward'] for r in results]))
        row = dict(episodes=episodes, transitions=transitions, learner_updates=updates,
                   mean_training_loss=float(np.mean(losses)) if losses else None,
                   validation_mean_private_reward=score,
                   validation_final_poa=float(np.mean([r['final']['poa'] for r in results])),
                   validation_final_gpop=float(np.mean([r['final']['gpop'] for r in results])),
                   elapsed_seconds=time.monotonic()-start)
        # Episode zero is a diagnostic only, never a trained-policy candidate.
        if episodes > 0 and (best is None or score > best):
            best, best_episode = score, episodes
            torch.save(net.state_dict(), out/'best.pt')
        torch.save(net.state_dict(), out/'latest.pt')
        row.update(best_episode=best_episode, best_validation_mean_private_reward=best)
        history.append(row)
        dump(out/'training_history.json', history)
        losses.clear()
        print(json.dumps(dict(training_seed=seed, **row)), flush=True)

    validate(0)
    for offset in range(0, cfg['episodes'], cfg['parallel_cities']):
        b = min(cfg['parallel_cities'], cfg['episodes']-offset)
        cities = [generate_city(rng) for _ in range(b)]
        loc, pop = np.array([c[0] for c in cities]), np.array([c[1] for c in cities])
        pending_x = np.zeros((b, N, 19), np.float32)
        pending_a = np.zeros((b, N), np.int64)
        pending_r = np.zeros((b, N), np.float32)
        epsilon = max(cfg['epsilon_min'], 1-(1-cfg['epsilon_min'])*offset/cfg['epsilon_anneal_episodes'])
        for rnd in range(cfg['rounds']):
            order = np.array([rng.permutation(N) for _ in range(b)])
            for turn in range(N):
                agent = order[:, turn]
                ix = np.arange(b)
                x, valid = observe(pop, loc, agent, remaining=cfg['rounds']-rnd)
                if rnd:
                    # Link the SAME resident's previous choice to its next turn.
                    assert np.array_equal(pending_a[ix, agent], loc[ix, agent])
                    replay.add(pending_x[ix, agent], pending_a[ix, agent], pending_r[ix, agent],
                               x, valid, np.zeros(b, bool))
                    transitions += b
                a, _ = choose(qvalues(net, x), valid, 'greedy', rng, epsilon=epsilon)
                r = move(pop, loc, agent, a)
                pending_x[ix, agent], pending_a[ix, agent], pending_r[ix, agent] = x, a, r
                if rnd == cfg['rounds']-1:
                    nx, nv = observe(pop, loc, agent, remaining=0)
                    replay.add(x, a, r, nx, nv, np.ones(b, bool))
                    transitions += b
                ticks += 1
                if ticks % cfg['learn_every_ticks'] == 0 and replay.n >= cfg['warmup_transitions']:
                    tx, ta, tr, nx, nv, done = replay.sample(cfg['batch_size'])
                    with torch.no_grad():
                        na = net(nx).masked_fill(~nv, -torch.inf).argmax(dim=1)
                        nq = target(nx).gather(1, na[:, None]).squeeze(1)
                        # Every private reward is in [0,1]; enforce its known finite-horizon bound.
                        remaining = nx[:, -1]*10
                        bound = (1-cfg['gamma']**remaining)/(1-cfg['gamma'])
                        nq = torch.minimum(nq.clamp(min=0),bound)
                        y = tr+cfg['gamma']*nq*(~done)
                    pred = net(tx).gather(1, ta[:, None]).squeeze(1)
                    loss = torch.nn.functional.mse_loss(pred, y)
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
                    optim.step()
                    losses.append(float(loss))
                    updates += 1
                    if updates % cfg['target_update_interval'] == 0:
                        target.load_state_dict(net.state_dict())
        completed = offset+b
        if completed % cfg['validation_interval'] == 0 or completed == cfg['episodes']:
            validate(completed)
    assert transitions == cfg['episodes']*cfg['rounds']*N
    torch.save(net.state_dict(), out/'final.pt')
    dump(out/'complete.json', dict(training_seed=seed, episodes=cfg['episodes'], transitions=transitions,
         learner_updates=updates, best_episode=best_episode, selection_metric='validation_mean_private_reward',
         best_checkpoint_sha256=sha(out/'best.pt'), final_checkpoint_sha256=sha(out/'final.pt'),
         elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--config', type=Path, default=HERE/'protocol.json')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    train(args.seed, cfg['training'], args.out or HERE/'results'/f'seed{args.seed}')
