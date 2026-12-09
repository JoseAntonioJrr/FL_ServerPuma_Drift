import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "system"))

from client import map_sequential_to_simplemodel
from model import SimpleModel
from prunning import prune_and_restructure
from server import FederatedLearningServer


def _make_server(model):
    server = FederatedLearningServer.__new__(FederatedLearningServer)
    server.global_model = model
    server.global_state = model.state_dict()
    server.args = types.SimpleNamespace(device="cpu")
    server.client_masks = {}
    server.client_mask_map = {}
    server.time_threshold = 0.0
    server.clients_info = {}
    return server


class PruningAggregationTests(unittest.TestCase):
    def test_pruning_history_tolerates_none_training_time(self):
        server = _make_server(SimpleModel(in_features=3, num_classes=10, dim=1600))
        server.time_threshold = 100.0
        info = {"training_time": None}
        server.clients_info[0] = info
        self.assertAlmostEqual(
            server._adjust_pruning_with_history(0, 0.4), 0.4)

        # A null sample must not crash and must not look like a slowdown.
        info["last_training_time"] = 5.0
        self.assertAlmostEqual(
            server._adjust_pruning_with_history(0, 0.4), 0.4)

        # Slowdown paths still work.
        info["training_time"] = 8.0
        info["last_training_time"] = 5.0
        self.assertAlmostEqual(
            server._adjust_pruning_with_history(0, 0.4), 0.45)

    def test_pruned_client_update_reconstructs_global_model(self):
        """A pruned update that equals the original weights must round-trip."""
        for rate in (0.2, 0.5, 0.62):
            with self.subTest(rate=rate):
                model = SimpleModel(in_features=3, num_classes=10, dim=1600)
                pruned, masks = prune_and_restructure(
                    model=model, pruning_rate=rate, size_fc=25,
                    data="Cifar10_astra_test")
                server = _make_server(model)
                server.client_masks[0] = masks
                server._build_client_mask_map(0, masks)

                local = map_sequential_to_simplemodel(pruned.state_dict())
                global_state = model.state_dict()
                aggregated = server.aggregate_models(
                    [local], global_state, [1.0])

                for key, expected in global_state.items():
                    self.assertTrue(
                        torch.allclose(aggregated[key], expected),
                        msg=f"rate={rate} key={key} was not reconstructed")

    def test_pruned_conv_channels_are_contiguous_blocks(self):
        """The FC input must select full spatial blocks of retained channels."""
        model = SimpleModel(in_features=3, num_classes=10, dim=1600)
        pruned, masks = prune_and_restructure(
            model=model, pruning_rate=0.3, size_fc=25,
            data="Cifar10_astra_test")
        server = _make_server(model)
        server._build_client_mask_map(0, masks)
        out_idx, in_idx = server.client_mask_map[0]["fc1.0.weight"]

        conv2_keep = (masks[1].abs().sum(dim=(1, 2, 3)) > 0).nonzero().flatten()
        expected = torch.cat([
            conv2_keep * 25 + offset
            for offset in range(25)
        ]).sort().values
        self.assertTrue(torch.equal(in_idx.cpu(), expected))
        self.assertEqual(len(out_idx), pruned.state_dict()["7.weight"].shape[0])

    def test_scatter_preserves_global_values_outside_the_client_support(self):
        server = _make_server(SimpleModel(in_features=3, num_classes=10, dim=1600))
        global_val = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        local_val = torch.tensor([[100.0, 101.0], [102.0, 103.0]])
        out_idx = torch.tensor([0, 2])
        in_idx = torch.tensor([1, 3])
        aligned = server._scatter_to_global(
            local_val, global_val, out_idx, in_idx)
        expected = global_val.clone()
        expected[out_idx[:, None], in_idx[None, :]] = local_val
        self.assertTrue(torch.equal(aligned, expected))
        # The pruned position keeps its previous global value instead of 0.
        self.assertEqual(aligned[1, 1].item(), global_val[1, 1].item())

    def test_mismatched_mask_keeps_global_instead_of_corrupting(self):
        model = SimpleModel(in_features=3, num_classes=10, dim=1600)
        server = _make_server(model)
        key = "conv1.0.weight"
        global_val = model.state_dict()[key]
        local_val = torch.zeros(4, 3, 5, 5)
        server.client_mask_map[0] = {key: (
            torch.tensor([0, 1]), torch.arange(3))}
        aligned = server._align_to_global_structure(
            local_val, global_val, key, {}, 0)
        self.assertTrue(torch.equal(aligned, global_val))


if __name__ == "__main__":
    unittest.main()
