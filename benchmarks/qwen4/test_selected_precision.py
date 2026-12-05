import unittest

import torch

from selected_precision import SelectedPrecision


class Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 4
        self.weight = torch.nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(4, 2, 3) / 8,
                                         requires_grad=False)
        self.fail = False

    def forward(self, states, ids, weights):
        if self.fail:
            raise RuntimeError("fixture failure")
        result = torch.zeros((len(states), 2), dtype=states.dtype)
        for token in range(len(states)):
            for index in range(ids.shape[1]):
                result[token] += torch.nn.functional.linear(states[token], self.weight[ids[token, index]]) * weights[token, index]
        return result


class SelectedPrecisionTests(unittest.TestCase):
    def test_selected_widening_matches_full_f32_and_restores_original_parameters(self):
        full = Experts()
        source = Experts().to(torch.bfloat16)
        original = source.weight
        stage = SelectedPrecision(source)
        self.addCleanup(stage.close)
        states = torch.tensor([[1., 2., 3.], [3., 1., 2.]])
        ids = torch.tensor([[3, 1], [1, 3]])
        weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
        torch.testing.assert_close(source(states, ids, weights), full(states, ids, weights), rtol=0, atol=0)
        self.assertIs(source.weight, original)
        self.assertEqual(source.num_experts, 4)

    def test_failed_forward_restores_the_original_target(self):
        source = Experts().to(torch.bfloat16)
        original = source.weight
        stage = SelectedPrecision(source)
        self.addCleanup(stage.close)
        source.fail = True
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            source(torch.ones(1, 3), torch.tensor([[3]]), torch.ones(1, 1))
        self.assertIs(source.weight, original)
        self.assertEqual(source.num_experts, 4)
        self.assertFalse(stage.active)


if __name__ == "__main__":
    unittest.main()
