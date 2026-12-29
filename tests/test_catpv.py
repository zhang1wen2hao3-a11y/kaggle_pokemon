import unittest
from dataclasses import replace

import torch

from catpv import CatPVModel, ModelConfig, TokenBatch, TokenType, get_preset


def tiny_config(**overrides):
    cfg = ModelConfig(
        d=64,
        heads=4,
        ffn=128,
        enc_layers=4,
        dec_layers=2,
        pre_belief_layers=2,
        input_dim=32,
        num_roles=8,
        max_prefix_len=8,
        vocab_size=32,
        num_option_types=8,
        card_embed_dim=16,
        action_type_embed_dim=8,
        prediction_hidden_dim=32,
        value_hidden_dim=32,
    )
    return replace(cfg, **overrides)


def make_batch(cfg, batch=2, length=10, edges=True):
    token_type = torch.zeros(batch, length, dtype=torch.long)
    token_type[:, 0] = int(TokenType.ROOT)
    token_type[:, 1] = int(TokenType.ENTITY)
    token_type[:, 2] = int(TokenType.ATTACHMENT)
    token_type[:, 3] = int(TokenType.CONTEXT)
    token_type[:, 4] = int(TokenType.OPTION)
    token_type[:, 5] = int(TokenType.OPTION)
    token_type[:, 6] = int(TokenType.STOP)

    mask = torch.zeros(batch, length, dtype=torch.bool)
    mask[:, :7] = True
    option_mask = torch.zeros(batch, length, dtype=torch.bool)
    option_mask[:, 4:7] = True

    if edges:
        edge_count = 3
        edge_src = torch.tensor([[1, 2, 3]] * batch, dtype=torch.long)
        edge_dst = torch.tensor([[0, 1, 2]] * batch, dtype=torch.long)
        edge_type = torch.tensor([[0, 1, 2]] * batch, dtype=torch.long)
        edge_mask = torch.ones(batch, edge_count, dtype=torch.bool)
    else:
        edge_src = torch.zeros(batch, 0, dtype=torch.long)
        edge_dst = torch.zeros(batch, 0, dtype=torch.long)
        edge_type = torch.zeros(batch, 0, dtype=torch.long)
        edge_mask = torch.zeros(batch, 0, dtype=torch.bool)

    return TokenBatch(
        content=torch.randn(batch, length, cfg.input_dim),
        token_type=token_type,
        role=torch.zeros(batch, length, dtype=torch.long),
        mask=mask,
        option_mask=option_mask,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_type=edge_type,
        edge_mask=edge_mask,
    )


class CatPVShapeTest(unittest.TestCase):
    def test_prototype_parameter_count(self):
        model = CatPVModel(get_preset("prototype_16m"))
        self.assertGreater(model.parameter_count, 14_000_000)
        self.assertLess(model.parameter_count, 18_000_000)

    def test_prediction_and_belief_shapes(self):
        cfg = tiny_config()
        model = CatPVModel(cfg)
        out = model(make_batch(cfg))
        b, length = 2, 10
        self.assertEqual(out["logits"].shape, (b, 1, length))
        self.assertEqual(out["value"].shape, (b,))
        self.assertEqual(out["preds"]["threat"].shape, (b,))
        self.assertEqual(out["preds"]["opp_hand_counts"].shape, (b, cfg.vocab_size))
        self.assertEqual(
            out["preds"]["opp_next_action_type"].shape,
            (b, cfg.num_option_types),
        )
        self.assertIsNone(out["belief_tokens"])

    def test_injection_adds_one_token_per_enabled_head(self):
        cfg = tiny_config()
        batch = make_batch(cfg)
        for injection in ("stopgrad", "joint"):
            model = CatPVModel(cfg.replace(injection=injection))
            out = model(batch)
            self.assertEqual(
                out["memory"].shape[1],
                batch.mask.shape[1] + cfg.num_belief_tokens,
            )
            self.assertEqual(
                out["belief_tokens"].shape,
                (2, cfg.num_belief_tokens, cfg.d),
            )

    def test_invalid_options_are_masked(self):
        cfg = tiny_config()
        model = CatPVModel(cfg)
        batch = make_batch(cfg)
        logits = model(batch)["logits"][0, 0]
        self.assertTrue(torch.all(logits[~batch.option_mask[0]] == -1e9))

    def test_prefix_teacher_forcing_shape(self):
        cfg = tiny_config()
        model = CatPVModel(cfg)
        batch = make_batch(cfg)
        prefix = torch.tensor([[4], [5]], dtype=torch.long)
        out = model(batch, prefix_indices=prefix)
        self.assertEqual(out["logits"].shape, (2, 2, 10))

    def test_empty_relation_edges(self):
        cfg = tiny_config()
        model = CatPVModel(cfg)
        out = model(make_batch(cfg, edges=False))
        self.assertTrue(torch.isfinite(out["value"]).all())

    def test_min_max_mask_stop_and_options(self):
        cfg = tiny_config()
        model = CatPVModel(cfg)
        batch = make_batch(cfg)
        batch.min_count = torch.tensor([1, 1], dtype=torch.long)
        batch.max_count = torch.tensor([1, 1], dtype=torch.long)
        prefix = torch.tensor([[4], [4]], dtype=torch.long)
        logits = model(batch, prefix_indices=prefix)["logits"]
        stop = 6
        # Position 0 predicts the first pick (0 picks made): STOP is illegal.
        self.assertTrue(torch.all(logits[:, 0, stop] == -1e9))
        self.assertTrue(torch.all(logits[:, 0, 4] > -1e8))
        # Position 1 predicts the second pick (1 pick made): only STOP is legal.
        self.assertTrue(torch.all(logits[:, 1, stop] > -1e8))
        for option_pos in (4, 5):
            self.assertTrue(torch.all(logits[:, 1, option_pos] == -1e9))

    def test_min_count_keeps_stop_masked_until_minimum(self):
        cfg = tiny_config()
        model = CatPVModel(cfg)
        batch = make_batch(cfg)
        batch.min_count = torch.tensor([2, 2], dtype=torch.long)
        batch.max_count = torch.tensor([3, 3], dtype=torch.long)
        prefix = torch.tensor([[4], [4]], dtype=torch.long)
        logits = model(batch, prefix_indices=prefix)["logits"]
        self.assertTrue(torch.all(logits[:, :2, 6] == -1e9))

    def test_greedy_decode_is_no_repeat_and_stops(self):
        cfg = tiny_config()
        model = CatPVModel(cfg)
        batch = make_batch(cfg)
        decoded = model.greedy_decode(batch)
        stop_index = 6
        for picks in decoded:
            self.assertTrue(picks)
            self.assertEqual(picks[-1], stop_index)
            self.assertEqual(len(picks), len(set(picks)))
            self.assertTrue(set(picks).issubset({4, 5, 6}))


class CatPVGradientTest(unittest.TestCase):
    def test_aux_loss_respects_aux_detach(self):
        cfg = tiny_config()
        batch = make_batch(cfg)
        for aux_detach in (True, False):
            model = CatPVModel(cfg.replace(aux_detach=aux_detach))
            out = model(batch)
            model.zero_grad()
            out["preds"]["threat"].sum().backward()
            encoder_grad = model.token_embedder.content.weight.grad
            head_grad = model.prediction_heads.threat_head.weight.grad
            self.assertIsNotNone(head_grad)
            self.assertGreater(float(head_grad.abs().sum()), 0.0)
            if aux_detach:
                self.assertTrue(
                    encoder_grad is None
                    or float(encoder_grad.abs().sum()) == 0.0
                )
            else:
                self.assertIsNotNone(encoder_grad)
                self.assertGreater(float(encoder_grad.abs().sum()), 0.0)

    def test_joint_belief_path_reaches_heads(self):
        cfg = tiny_config()
        batch = make_batch(cfg)
        for injection in ("stopgrad", "joint"):
            model = CatPVModel(
                cfg.replace(
                    injection=injection,
                    aux_detach=True,
                    belief_gate_init=1.0,
                )
            )
            out = model(batch)
            model.zero_grad()
            (out["logits"].sum() + out["value"].sum()).backward()
            head_grad = model.prediction_heads.threat_head.weight.grad
            has_head_grad = (
                head_grad is not None and float(head_grad.abs().sum()) > 0.0
            )
            self.assertEqual(has_head_grad, injection == "joint")


    def test_history_token_type_is_supported(self):
        cfg = tiny_config()
        batch = make_batch(cfg)
        batch.token_type[:, 3] = int(TokenType.HISTORY_SUMMARY)
        out = CatPVModel(cfg)(batch)
        self.assertTrue(torch.isfinite(out["preds"]["opp_hand_counts"]).all())



if __name__ == "__main__":
    unittest.main()
