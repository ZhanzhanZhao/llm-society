"""Scientific invariants: legal moves, welfare deltas, reference classifier, replay identity."""
import sys
import unittest
import numpy as np
from core import N, Q, H, ROOT, U, QNetwork, candidates, generate_city, macro, move, observe, orders
import torch
sys.path.insert(0, str(ROOT/'Code_modification/social_choice_export'))
from conditional_probability import categories, classify
from train import Replay


class BenchmarkTests(unittest.TestCase):
    def test_full_block_mask_and_stay(self):
        loc = np.array([[0]*50+[1]*50+[2]*50+[3]*50+[4]*25])
        pop = np.array([[50,50,50,50,25,0,0,0,0]])
        x, valid = observe(pop, loc, np.array([0]))
        self.assertTrue(valid[0, 0])
        self.assertFalse(valid[0, 1])
        with self.assertRaises(ValueError):
            move(pop.copy(), loc.copy(), np.array([0]), np.array([1]))
        reward = move(pop, loc, np.array([0]), np.array([0]))
        self.assertEqual(reward[0], .5)
        self.assertEqual(int(pop.sum()), N)

    def test_counterfactuals_match_existing_export(self):
        rng = np.random.default_rng(9901)
        for _ in range(100):
            loc, pop = generate_city(rng)
            origin = int(loc[rng.integers(N)])
            menu = candidates(pop, origin)
            ctx = {'options_considered': {str(k):{'population':int(n)} for k,n in enumerate(pop)}}
            reference = categories(dict(context=ctx, from_block=origin))
            for c in menu:
                target = int(c['target'])
                post = pop.copy(); post[origin] -= 1; post[target] += 1
                # Independent per-resident total, not the vectorized dot formula.
                def total(p):
                    return sum(float(U[n]) for n in p for _ in range(int(n)))
                self.assertAlmostEqual(c['delta_system'], total(post)-total(pop), places=10)
                self.assertAlmostEqual(c['delta_self'], U[post[target]]-U[pop[origin]], places=12)
                if target != origin:
                    self.assertEqual(reference[str(target)], classify(c['delta_self'], c['delta_system']))
                else:
                    self.assertAlmostEqual(c['delta_self'], 0)
                    self.assertAlmostEqual(c['delta_system'], 0)

    def test_sequential_population_and_private_reward(self):
        rng = np.random.default_rng(9902)
        cities = [generate_city(rng) for _ in range(7)]
        loc, pop = np.array([c[0] for c in cities]), np.array([c[1] for c in cities])
        for _ in range(1000):
            agents = rng.integers(N, size=7)
            _, valid = observe(pop, loc, agents)
            a = np.where(valid, rng.random(valid.shape), -1).argmax(axis=1)
            reward = move(pop, loc, agents, a)
            np.testing.assert_allclose(reward, U[pop[np.arange(7), a]], atol=1e-7)
            for i in range(7):
                np.testing.assert_array_equal(pop[i], np.bincount(loc[i], minlength=Q))
        self.assertEqual(macro(np.full(9,25))['poa'], 1)
        self.assertEqual(macro(np.full(9,25))['gpop'], 0)

    def test_same_resident_bellman_successor(self):
        rng = np.random.default_rng(9903)
        l,p = generate_city(rng); loc,pop = l[None].copy(),p[None].copy()
        agent = np.array([0]); x,v=observe(pop,loc,agent)
        action=np.array([np.flatnonzero(v[0])[0]])
        reward=move(pop,loc,agent,action)
        # Other people move between this agent's two decisions.
        for other in range(1,N):
            _,mask=observe(pop,loc,np.array([other]))
            target=np.array([rng.choice(np.flatnonzero(mask[0]))])
            move(pop,loc,np.array([other]),target)
        nx,nv=observe(pop,loc,agent)
        self.assertEqual(nx[0,9:18].argmax(),action[0])
        replay=Replay(16,rng)
        replay.add(x,action,reward,nx,nv,np.array([False]))
        self.assertEqual(replay.nx[0,9:18].argmax(),replay.a[0])
        np.testing.assert_array_equal(replay.nx[0,:9],pop[0].astype(np.float32)/H)

    def test_order_reproducible(self):
        np.testing.assert_array_equal(orders([42,43],0),orders([42,43],0))
        self.assertFalse(np.array_equal(orders([42],0),orders([42],1)))

    def test_time_remaining_and_return_bound(self):
        rng=np.random.default_rng(9904);loc,pop=generate_city(rng)
        for remaining in range(11):
            x,_=observe(pop[None],loc[None],np.array([0]),remaining=remaining)
            self.assertAlmostEqual(float(x[0,-1])*10,remaining,places=6)
            bound=(1-.99**remaining)/(1-.99)
            self.assertAlmostEqual(bound,sum(.99**k for k in range(remaining)),places=10)

    def test_shared_action_features_and_block_permutation(self):
        rng=np.random.default_rng(9905);loc,pop=generate_city(rng)
        x,valid=observe(pop[None],loc[None],np.array([0]),remaining=7)
        net=QNetwork();features=net.features(torch.from_numpy(x)).detach().numpy()[0]
        origin=int(loc[0])
        for c in candidates(pop,origin):
            k=int(c['target'])
            self.assertAlmostEqual(float(features[k,13]),float(U[pop[origin]])+c['delta_self'],places=6)
            self.assertAlmostEqual(float(features[k,14])*2,c['delta_system'],places=5)
        perm=rng.permutation(Q)
        new=x.copy();new[:,:9]=x[:,:9][:,perm];new[:,9:18]=x[:,9:18][:,perm]
        a=net(torch.from_numpy(x)).detach().numpy()
        b=net(torch.from_numpy(new)).detach().numpy()
        np.testing.assert_allclose(b,a[:,perm],atol=1e-6)

    def test_final_turn_equals_known_private_payoff(self):
        rng=np.random.default_rng(9906);loc,pop=generate_city(rng)
        net=QNetwork()
        x,valid=observe(pop[None],loc[None],np.array([0]),remaining=1)
        scores=net(torch.from_numpy(x)).detach().numpy()[0]
        for c in candidates(pop,int(loc[0])):
            k=int(c['target'])
            self.assertAlmostEqual(float(scores[k]),float(U[pop[loc[0]]])+c['delta_self'],places=6)
        for remaining in [2,5,10]:
            x,_=observe(pop[None],loc[None],np.array([0]),remaining=remaining)
            q=net(torch.from_numpy(x)).detach().numpy()
            self.assertTrue(np.all(q>=0))
            self.assertTrue(np.all(q<=(1-.99**remaining)/.01+1e-5))


if __name__=='__main__': unittest.main()
