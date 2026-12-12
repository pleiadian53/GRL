"""
Tests for the command-line workflows: train, then evaluate and visualize the result.
"""

import torch

from grl.workflows.evaluate import evaluate
from grl.workflows.train import train
from grl.workflows.visualize import visualize_operator


def test_checkpoint_round_trip(tmp_path):
    """A checkpoint written by train() can be read by evaluate() and visualize_operator()."""
    train(num_episodes=1, max_steps=5, device="cpu", save_dir=str(tmp_path))
    checkpoint = tmp_path / "final_checkpoint.pt"
    
    # weights_only=True accepts plain values and tensors only.
    assert "policy_state_dict" in torch.load(checkpoint, weights_only=True)
    
    metrics = evaluate(str(checkpoint), num_episodes=2, max_steps=5, device="cpu")
    assert 0.0 <= metrics["success_rate"] <= 1.0
    
    figure = visualize_operator(str(checkpoint), output_dir=str(tmp_path), resolution=5)
    assert figure.exists()
