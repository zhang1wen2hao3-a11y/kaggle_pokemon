from pathlib import Path
import unittest

import torch
import yaml

from cardcache.features import FEATURE_DIM, collate_graphs, load_card_graphs
from cardcache.model import CardProgramTransformer


class CardCacheTests(unittest.TestCase):
    def test_feature_and_transformer_shapes(self):
        paths = sorted(Path("cards").glob("*.yaml"))[:2]
        cards = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in paths]
        graphs = load_card_graphs(cards)
        batch = collate_graphs(graphs)
        self.assertEqual(batch["features"].shape[-1], FEATURE_DIM)
        model = CardProgramTransformer()
        with torch.no_grad():
            h, recon = model(
                batch["features"],
                batch["node_mask"],
                batch["edge_src"],
                batch["edge_dst"],
                batch["edge_type"],
                batch["edge_mask"],
            )
        self.assertEqual(h.shape[0], 2)
        self.assertEqual(h.shape[-1], model.d_model)
        self.assertEqual(recon.shape[-1], FEATURE_DIM)

    def test_frozen_cache_shapes(self):
        cache_path = Path("data/card_cache/cache.npz")
        if not cache_path.exists():
            self.skipTest("card cache not built")
        import numpy as np

        data = np.load(cache_path)
        self.assertEqual(data["card_vecs"].shape[1], 64)
        self.assertEqual(data["attack_vecs"].shape[1], 64)
        self.assertEqual(data["card_ids"].shape[0], data["card_vecs"].shape[0])


if __name__ == "__main__":
    unittest.main()
