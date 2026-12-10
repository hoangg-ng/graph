"""Tests for evaluation protocol v2 (2026-12-03, PROTOCOL_V2.md). Run: python -m unittest test_protocol_v2 -v

Small synthetic datasets (20 days, 10 nodes, 5-minute steps, series starting at 07:00 so the training period does not
start at midnight) are written with prep.prepare_v2 into a temporary directory; train.main runs on the CPU (exact
arithmetic, so invariance is checked with equality up to 1e-6).

Invariance tests (spatial leakage): dataset B = dataset A with every observation of the held-out nodes changed
(x3 + 50, all channels, all time steps). With protocol v2 the training loss and the validation MAE of every epoch
(computed on the seen nodes) must be identical for A and B, for every identity; with the legacy validation mean
(--val_mean legacy) they must differ (the leak the fix removes). Dataset C = A with the held-out nodes changed only in
the training period (their stored history), live test inputs unchanged: a 0-day evaluation must not change.
"""
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

import prep
import protocol

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS, N, SPD = 20, 10, 288
START = '2020-01-06 07:00'


def synth(seed=0):
    rng = np.random.default_rng(seed)
    T = DAYS * SPD
    t = np.arange(T)
    tod = ((t + 84) % SPD) / SPD                          # 07:00 start
    base = 1 + 0.8 * np.sin(2 * np.pi * (tod - 0.3))[:, None]
    scale = rng.uniform(50, 300, N)[None]
    flow = np.clip(base * scale + rng.normal(0, 10, (T, N)), 0, None)
    flow[rng.random((T, N)) < 0.01] = 0                   # missing readings, as in PEMS
    occ = flow / 1000 + rng.normal(0, 0.005, (T, N))
    spd_ = 65 - flow / 20 + rng.normal(0, 1, (T, N))
    return np.stack([flow, occ, spd_], -1).astype(np.float32)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='protov2_')
        raw = synth()
        cls.raw = raw
        cls.hold = protocol.holdout_mask(N, 0.2, 123)
        b1, _ = protocol.split_bounds(len(raw))
        B = raw.copy(); B[:, cls.hold] = B[:, cls.hold] * 3 + 50                     # held-out nodes changed everywhere
        Cc = raw.copy(); Cc[:b1, cls.hold] = Cc[:b1, cls.hold] * 3 + 50              # only their stored history
        for name, r in (('A', raw), ('B', B), ('C', Cc)):
            prep.prepare_v2(f'SYN{name}', r, START, 5, cls.tmp, max_seq=12, horizon=12,
                            channels=['flow', 'occupancy', 'speed'])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


def run(tmp, ds, tag, extra, eval_ckpt=None, eval_extra=()):
    import train
    out = os.path.join(tmp, 'res', f'{ds}_{tag}.json')
    base = ['--dataset', ds, '--data_dir', tmp, '--device', 'cpu', '--seq_len', '12', '--arm', os.environ.get('TEST_ARM', 'lite'), '--seed', '0',   # 2026-12-10: TEST_ARM=mage for full MAGE v2
           
            '--holdout', '0.2', '--hold_seed', '123', '--bs', '16', '--epochs', '2', '--max_batches', '3',
            '--scpt_steps', '5'] + list(extra)
    if eval_ckpt:
        out = out.replace('.json', '_eval.json')
        train.main(base + ['--eval_ckpt', eval_ckpt, '--out', out] + list(eval_extra))
    else:
        train.main(base + ['--out', out])
    with open(out) as f:
        return json.load(f), out


def ckpt_of(out):
    return os.path.join(os.path.dirname(out), 'ckpt', os.path.basename(out).replace('.json', '.pt'))


IDS = {
    'ours': ['--identity', 'hrel', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1'],
    'pca': ['--identity', 'wpca'],
    'pca_win_prior': ['--identity', 'wpca', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1'],
    'hrel': ['--identity', 'hrel'],
    'none': ['--identity', 'none'],
    'scpt': ['--identity', 'scpt'],
    'cini': ['--identity', 'cini'],
    'eac': ['--identity', 'eac'],
    'scsamg': ['--identity', 'scsamg', '--epochs', '1', '--max_batches', '2'],
    'learned': ['--identity', 'learned'],                 # 2026-12-10
}


# ------------------------------------------------------------------------------------------------ unit tests
class TestSplit(unittest.TestCase):
    def test_targets_disjoint(self):
        for T, L, H in [(17856, 288, 12), (16992, 288, 12), (1000, 12, 12), (500, 3, 3), (777, 24, 6)]:
            tr, va, te = protocol.split_indices(T, L, H)
            b1, b2 = protocol.split_bounds(T)
            self.assertTrue(protocol.check_split(tr, va, te, L, H, T, b1, b2))
            st = [protocol.target_set(i, H) for i in (tr, va, te)]
            self.assertTrue(st[0].isdisjoint(st[1]) and st[0].isdisjoint(st[2]) and st[1].isdisjoint(st[2]))
            self.assertLess(max(st[0]), b1); self.assertGreaterEqual(min(st[1]), b1)
            self.assertLess(max(st[1]), b2); self.assertGreaterEqual(min(st[2]), b2)
            for i in (tr, va, te):                         # inputs precede targets, inside the series
                self.assertTrue((i - L + 1 >= 0).all() and (i + H < T).all())

    def test_v1_split_overlaps(self):                     # the problem being fixed: 11 shared targets per boundary
        T, L, H = 17856, 288, 12
        idx = np.arange(L - 1, T - H); n_tr, n_va = round(len(idx) * 0.6), round(len(idx) * 0.2)
        tr, va = idx[:n_tr], idx[n_tr:n_tr + n_va]
        self.assertEqual(len(protocol.target_set(tr, H) & protocol.target_set(va, H)), H - 1)

    def test_shared_targets_across_input_lengths(self):   # same target timestamps for every input length <= max_seq
        T, M, H = 5000, 288, 12
        a = protocol.split_indices(T, M, H)
        for L in (12, 48, 288):
            protocol.check_split(*a, L, H, T)

    def test_adapt_split(self):
        for k in (1, 3, 7):
            lo, hi = 1000, 1000 + k * SPD
            fit, val, c = protocol.adapt_split(lo, hi, 12, 12)
            self.assertGreater(len(fit), 0); self.assertGreater(len(val), 0)
            self.assertTrue(protocol.target_set(fit, 12).isdisjoint(protocol.target_set(val, 12)))
            for o in (fit, val):
                self.assertTrue((o - 11 >= lo).all() and (o + 12 < hi).all())
            self.assertTrue((fit + 12 < c).all() and (val + 1 >= c).all())
        fit, val, _ = protocol.adapt_split(0, 30, 12, 12)  # too short: empty held-out set -> caller does not fit
        self.assertEqual(len(val), 0)


class TestNormalisation(unittest.TestCase):
    def test_seen_stats_invariant(self):
        raw = synth(1); hold = protocol.holdout_mask(N, 0.2, 124); b1 = 3000
        m1, s1 = protocol.norm_stats(raw, b1, ~hold)
        raw2 = raw.copy(); raw2[:, hold] = raw2[:, hold] * 10 + 300
        m2, s2 = protocol.norm_stats(raw2, b1, ~hold)
        np.testing.assert_array_equal(m1, m2); np.testing.assert_array_equal(s1, s2)
        z1, z2 = (raw - m1) / s1, (raw2 - m2) / s2
        np.testing.assert_array_equal(z1[:, ~hold], z2[:, ~hold])
        self.assertFalse(np.allclose(z1[:, hold], z2[:, hold]))
        ma, _ = protocol.norm_stats(raw, b1, None); mb, _ = protocol.norm_stats(raw2, b1, None)
        self.assertFalse(np.allclose(ma, mb))                  # v1 (all nodes) statistics move with held-out nodes
        np.testing.assert_allclose(z1 * s1 + m1, raw, rtol=1e-5, atol=1e-3)   # inverse transform
        m3, _ = protocol.norm_stats(np.where(np.arange(len(raw))[:, None, None] >= b1, 1e6, raw), b1, ~hold)
        np.testing.assert_array_equal(m1, m3)                  # val / test values never enter the statistics

    def test_constant_channel(self):
        raw = np.ones((100, 4, 2), np.float32)
        m, s = protocol.norm_stats(raw, 50)
        self.assertTrue(np.all(s == 1.0))

    def test_load_v2(self):
        tmp = tempfile.mkdtemp()
        try:
            raw = synth(2)
            prep.prepare_v2('X', raw, START, 5, tmp, max_seq=12, horizon=12)
            L = protocol.load_v2(tmp, 'X', 0.2, 125)
            hold = protocol.holdout_mask(N, 0.2, 125)
            m, s = protocol.norm_stats(raw, L['meta']['b1'], ~hold)
            np.testing.assert_allclose(L['mean'], m); np.testing.assert_allclose(L['std'], s)
            np.testing.assert_allclose(L['data'][..., :3] * L['std'] + L['mean'], raw, rtol=1e-5, atol=1e-3)
            self.assertTrue(np.allclose(L['data'][..., 3], L['data'][:, :1, 3]))   # calendar: not normalised
            L0 = protocol.load_v2(tmp, 'X', 0.0, 125)          # holdout 0: all nodes (v1-compatible statistics)
            np.testing.assert_allclose(L0['mean'], protocol.norm_stats(raw, L0['meta']['b1'])[0])
        finally:
            shutil.rmtree(tmp)


class TestHistoryWindow(unittest.TestCase):
    def test_window_rules(self):
        s0, D = 204, 11
        anchor = s0 + D * SPD
        self.assertEqual(protocol.history_window(0, 3, s0, D, SPD)[0], protocol.history_window(0, 3, s0, D, SPD)[1])
        self.assertEqual(protocol.history_window('full', 4, s0, D, SPD), (s0, anchor))
        for k in (1, 3, 7):
            for e in range(0, 5 if k == 7 else 7):
                lo, hi = protocol.history_window(k, e, s0, D, SPD)
                self.assertEqual(hi - lo, k * SPD); self.assertEqual(hi, anchor - e * SPD)
                self.assertGreaterEqual(lo, s0); self.assertEqual((lo - s0) % SPD, 0)   # whole days
        with self.assertRaises(ValueError):
            protocol.history_window(7, 6, s0, D, SPD)

    def test_methods_share_windows(self):
        """WindowIdentity (PCA, Hrel, Ours), SC-SAMG supports and the fitting methods (train.hist_window) read the same
        [lo, hi) for each (k, e)."""
        import id_features
        import samg_bb
        raw = synth(3); T = len(raw); b1, _ = protocol.split_bounds(T)
        _, tod, dow = prep.calendar(START, T, 5)
        data = np.concatenate([raw, np.broadcast_to(tod[:, None, None], (T, N, 1)),
                               np.broadcast_to(dow[:, None, None], (T, N, 1))], -1).astype(np.float32)
        s0, D, anchor = protocol.day_grid(tod, b1, SPD)
        self.assertEqual(s0, 204)
        mask = ~protocol.holdout_mask(N, 0.2, 123)
        for kind in ('hrel', 'pca'):
            w = id_features.WindowIdentity(raw, data, b1, mask, dev='cpu', kind=kind, k=4)
            self.assertEqual((w.s0, w.D), (s0, D))
            for k in (1, 3, 7):
                for e in range(0, D - k + 1):
                    self.assertEqual(w.window_steps(k, e), protocol.history_window(k, e, s0, D, SPD))
            self.assertEqual(w.window_steps(0), protocol.history_window('full', 0, s0, D, SPD))
        dt = torch.from_numpy(data); fl = torch.from_numpy(raw[..., 0])
        st = samg_bb.SupportTasks(dt, fl, b1, ~mask, 12, 12, 0.0, 1.0, 0, 'cpu', grid=(s0, D, SPD))
        for k in ('1', '3', '7', 'full'):
            for e in range(0, 3):
                self.assertEqual(st.window(k, e), protocol.history_window(k if k == 'full' else int(k), e, s0, D, SPD))
        self.assertEqual(st.window('val'), protocol.history_window(7, 0, s0, D, SPD))


class TestHoldout(unittest.TestCase):
    def test_same_draw_as_v1(self):
        for N_, seed in [(307, 123), (170, 124), (883, 125)]:
            rng = np.random.default_rng(seed)
            v1 = np.zeros(N_, bool); v1[rng.choice(N_, int(round(0.2 * N_)), replace=False)] = True
            np.testing.assert_array_equal(protocol.holdout_mask(N_, 0.2, seed), v1)
            r1 = protocol.split_record(v1, 0.2, seed); r2 = protocol.split_record(protocol.holdout_mask(N_, 0.2, seed), 0.2, seed)
            self.assertEqual(r1['split_sha256'], r2['split_sha256'])
        self.assertNotEqual(protocol.split_record(protocol.holdout_mask(307, 0.2, 123), 0.2, 123)['split_sha256'],
                            protocol.split_record(protocol.holdout_mask(307, 0.2, 124), 0.2, 124)['split_sha256'])


class TestMetrics(unittest.TestCase):
    def test_masked_metrics(self):
        from train import masked_metrics
        y = torch.tensor([[0.0, 10.0, 20.0, 40.0]]); p = torch.tensor([[5.0, 12.0, 17.0, 40.0]])
        mae, rmse, mape = masked_metrics(p, y)
        self.assertAlmostEqual(mae.item(), (2 + 3 + 0) / 3, places=5)
        self.assertAlmostEqual(rmse.item(), np.sqrt((4 + 9) / 3), places=5)
        self.assertAlmostEqual(mape.item(), 100 * (0.2 + 0.15) / 3, places=4)
        self.assertTrue(all(torch.isnan(v) for v in masked_metrics(p, torch.zeros_like(y))))


class TestWindowProbs(unittest.TestCase):
    def test_sample_probabilities(self):
        import id_features
        raw = synth(4); T = len(raw); b1, _ = protocol.split_bounds(T)
        _, tod, dow = prep.calendar(START, T, 5)
        data = np.concatenate([raw, np.broadcast_to(tod[:, None, None], (T, N, 1)),
                               np.broadcast_to(dow[:, None, None], (T, N, 1))], -1).astype(np.float32)
        w = id_features.WindowIdentity(raw, data, b1, np.ones(N, bool), dev='cpu', p0=0.1, p_full=0.3)
        pr = w.sample_probs()
        self.assertAlmostEqual(pr['full'], 0.27); self.assertAlmostEqual(pr['zero'], 0.1); self.assertAlmostEqual(pr['short'], 0.63)
        g = torch.Generator().manual_seed(0); n = 200000
        k = torch.randint(1, 8, (n,), generator=g); full = torch.rand(n, generator=g) < 0.3
        k = torch.where(full, torch.full_like(k, 99), k); k = torch.where(torch.rand(n, generator=g) < 0.1, torch.zeros_like(k), k)
        self.assertAlmostEqual((k == 99).float().mean().item(), 0.27, delta=0.005)   # same draw order as sample()
        self.assertAlmostEqual((k == 0).float().mean().item(), 0.10, delta=0.005)


class TestMeanScope(unittest.TestCase):
    def test_scope(self):
        import streams
        torch.manual_seed(0)
        a = SimpleNamespace(model_dim=32, recur_num=4, topk=2, node_num=N, feature_dim=3, second=0, minute=288, hour=0,
                            day=7, week=0, weekday=0, month=0, quarter=0, year=0, bs=4)
        m = streams.MAGEStream(a, arm='lite', identity='none', node_num=N, input_dim=5, output_dim=1, seq_len=12, horizon=12)
        hold = protocol.holdout_mask(N, 0.2, 123)
        m.mean_mask = torch.from_numpy(~hold)
        x = torch.randn(4, 12, N, 5); x[..., 3] = 0.5; x[..., 4] = 1 / 7
        x2 = x.clone(); x2[:, :, hold, :3] = x2[:, :, hold, :3] * 5 + 7
        m.eval()
        for scope, same in (('seen', True), ('all', False), ('legacy', False)):
            m.mean_scope = scope
            with torch.no_grad():
                d = (m(x) - m(x2))[..., ~hold, :].abs().max().item()
            self.assertEqual(d == 0, same, (scope, d))
        m.train(); m.mean_scope = 'legacy'                 # legacy train mode = seen nodes (v1 training was correct)
        torch.manual_seed(1); o1 = m(x)[0]; torch.manual_seed(1); o2 = m(x2)[0]
        self.assertEqual((o1 - o2)[..., ~hold, :].abs().max().item(), 0.0)


class TestSCPT(unittest.TestCase):
    def test_scpt_seen_statistics(self):
        import id_features
        raw = synth(5); T = len(raw); b1, _ = protocol.split_bounds(T)
        _, tod, _ = prep.calendar(START, T, 5)
        s0, D, anchor = protocol.day_grid(tod, b1, SPD)
        hold = protocol.holdout_mask(N, 0.2, 123)
        x1 = np.concatenate([raw[..., :1] / 100, tod[:, None, None].repeat(N, 1)], -1)
        x2 = x1.copy(); x2[:, hold, 0] = x2[:, hold, 0] * 5 + 3
        outs = []
        for x in (x1, x2):
            torch.manual_seed(0)
            outs.append(id_features.scpt_embedding_v2(x, b1, ~hold, (s0, anchor), dev='cpu', steps=5, spd=SPD))
        (E1, st1), (E2, st2) = outs
        torch.testing.assert_close(st1['mu'], st2['mu']); torch.testing.assert_close(st1['sd'], st2['sd'])
        torch.testing.assert_close(E1, E2)                 # held-out rows = default embedding during training
        # 0 days: default embedding, no stored data read (garbage stored history changes nothing)
        bad = x1.copy(); bad[:b1, hold, 0] = np.nan
        z1 = id_features.scpt_identity_v2(st1, x1, ~hold, E1, anchor, anchor, dev='cpu')
        z2 = id_features.scpt_identity_v2(st1, bad, ~hold, E1, anchor, anchor, dev='cpu')
        torch.testing.assert_close(z1, z2)
        # reloaded state -> same embedding for the same history
        tmp = tempfile.mkdtemp()
        try:
            torch.save(st1, os.path.join(tmp, 's.pt')); st1b = torch.load(os.path.join(tmp, 's.pt'))
            lo, hi = protocol.history_window(3, 1, s0, D, SPD)
            torch.testing.assert_close(id_features.scpt_identity_v2(st1, x1, ~hold, E1, lo, hi, dev='cpu'),
                                       id_features.scpt_identity_v2(st1b, x1, ~hold, E1, lo, hi, dev='cpu'))
            # only [lo, hi) is read: changing data outside it changes nothing
            x3 = x1.copy(); x3[:lo, hold, 0] += 9; x3[hi:, hold, 0] -= 9
            torch.testing.assert_close(id_features.scpt_identity_v2(st1, x1, ~hold, E1, lo, hi, dev='cpu'),
                                       id_features.scpt_identity_v2(st1, x3, ~hold, E1, lo, hi, dev='cpu'))
        finally:
            shutil.rmtree(tmp)


# ------------------------------------------------------------------------------------------------ end to end
class TestEndToEnd(Base):
    def assertLogEqual(self, r1, r2, msg=''):
        a, b = np.array(r1['log']), np.array(r2['log'])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6, err_msg=msg)

    def test_training_and_validation_invariant(self):
        for name, args in IDS.items():
            with self.subTest(identity=name):
                rA, _ = run(self.tmp, 'SYNA', name, args)
                rB, _ = run(self.tmp, 'SYNB', name, args)
                self.assertLogEqual(rA, rB, name)          # train loss and validation MAE (seen nodes) per epoch
                self.assertEqual(rA['norm']['mean'], rB['norm']['mean'])
                self.assertEqual(rA['split']['split_sha256'], rB['split']['split_sha256'])
                self.assertEqual(rA['val_mean'], 'seen')

    def test_test_phase_uses_all_nodes(self):
        rA, _ = run(self.tmp, 'SYNA', 'none_t', IDS['none'])
        rB, _ = run(self.tmp, 'SYNB', 'none_t', IDS['none'])
        self.assertNotAlmostEqual(rA['unseen']['seen_mae'], rB['unseen']['seen_mae'], places=6)

    def test_legacy_validation_leaks(self):
        args = IDS['ours'] + ['--val_mean', 'legacy']
        rA, _ = run(self.tmp, 'SYNA', 'ours_legacy', args)
        rB, _ = run(self.tmp, 'SYNB', 'ours_legacy', args)
        a, b = np.array(rA['log']), np.array(rB['log'])
        if os.environ.get('TEST_ARM', 'lite') == 'mage':   # 2026-12-10: full MAGE legacy (no --mask_unseen_all) also
            self.assertFalse(np.allclose(a[:, 1], b[:, 1], atol=1e-6))   # reads held-out nodes in the training hubs
        else:
            np.testing.assert_allclose(a[:, 1], b[:, 1], atol=1e-6)   # training loss: already seen-only in v1
        self.assertFalse(np.allclose(a[:, 2], b[:, 2], atol=1e-6))  # validation MAE: moved by held-out nodes

    def test_log_val_legacy(self):
        r, _ = run(self.tmp, 'SYNA', 'ours_diag', IDS['ours'] + ['--log_val_legacy', '1'])
        self.assertEqual(len(r['log_val_legacy']), len(r['log']))
        self.assertIn('best_epoch_val_legacy', r)

    def test_reproducible(self):
        r1, _ = run(self.tmp, 'SYNA', 'rep1', IDS['ours'])
        r2, _ = run(self.tmp, 'SYNA', 'rep2', IDS['ours'])
        self.assertLogEqual(r1, r2)
        self.assertEqual(r1['test_mae'], r2['test_mae'])

    def test_eval_zero_day_and_windows(self):
        ends = ['--hist_ends', '0,1', '--eval_days', '0,1,3,full']
        wins = {}
        for name in ('ours', 'pca', 'scpt', 'cini', 'scsamg', 'hrel'):
            _, out = run(self.tmp, 'SYNA', name + '_ev', IDS[name])
            ck = ckpt_of(out)
            ev = ends + (['--eval_finetune', '10'] if name == 'cini' else [])
            if name == 'scsamg':
                ev = ['--hist_ends', '0,1', '--eval_days', '1,3,full']
            eA, _ = run(self.tmp, 'SYNA', name + '_ev', IDS[name], ck, ev)
            eC, _ = run(self.tmp, 'SYNC', name + '_ev', IDS[name], ck, ev + ['--allow_ckpt_mismatch', '1'])
            if name != 'scsamg':                           # 0 days: stored history of held-out nodes not used
                self.assertAlmostEqual(eA['unseen_all']['0'][0], eC['unseen_all']['0'][0], places=5, msg=name)
                if name in ('ours', 'pca', 'scpt', 'hrel'):   # 1 day reads the changed history (fitting may pick 'none')
                    self.assertNotAlmostEqual(eA['unseen_all']['1'][0], eC['unseen_all']['1'][0], places=5, msg=name)
            wins[name] = eA['history_windows']
            g = eA['history_grid']
            for key, (lo, hi, *_r) in eA['history_windows'].items():
                d, e = key.split('@')
                self.assertEqual((lo, hi), protocol.history_window('full' if d == 'full' else int(d), int(e),
                                                                   g['s0'], g['n_train_days'], g['steps_per_day']))
                self.assertLessEqual(hi, g['train_end'])
        keys = set.intersection(*[set(w) - {'0@0'} for w in wins.values()])
        self.assertTrue({'1@0', '1@1', '3@0', 'full@0'} <= keys)
        for k in keys:                                     # every method, the same [start, end)
            self.assertEqual(len({tuple(w[k][:2]) for w in wins.values()}), 1, k)

    def test_ckpt_mismatch(self):
        _, out = run(self.tmp, 'SYNA', 'mm', IDS['ours'])
        import train
        with self.assertRaises(ValueError):                # different held-out draw
            train.main(['--dataset', 'SYNA', '--data_dir', self.tmp, '--device', 'cpu', '--arm', 'lite',
                        '--holdout', '0.2', '--hold_seed', '124', '--eval_ckpt', ckpt_of(out),
                        '--out', os.path.join(self.tmp, 'mm_bad.json')] + IDS['ours'])
        with self.assertRaises(ValueError):                # different identity settings
            train.main(['--dataset', 'SYNA', '--data_dir', self.tmp, '--device', 'cpu', '--arm', 'lite',
                        '--holdout', '0.2', '--hold_seed', '123', '--eval_ckpt', ckpt_of(out),
                        '--out', os.path.join(self.tmp, 'mm_bad.json'), '--identity', 'hrel', '--id_window', '1'])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, 'mm_bad.json')))


if __name__ == '__main__':
    unittest.main()
