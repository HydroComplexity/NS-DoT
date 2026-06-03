"""
Optimization Loss Functions Module.
Implements standard deterministic MSE loss and probabilistic Gaussian NLL loss wrappers.
"""

import torch
import torch.nn as nn

class ProbabilisticGaussianNLLLoss(nn.Module):
    """
    Implements a wrapper around PyTorch's GaussianNLLLoss to evaluate probabilistic
    outputs containing predicted means and pre-computed variances.
    """
    def __init__(self, eps: float = 1e-8):
        super(ProbabilisticGaussianNLLLoss, self).__init__()
        self.nll_loss = nn.GaussianNLLLoss(eps=eps)

    def forward(self, pred_tuple, target) -> torch.Tensor:
        """
        Args:
            pred_tuple: A list or tuple containing [pred_mean, pred_variance]
                        where each tensor has shape:
                        - [Batch, SeqLen * FeatureLength, 1] for flat tasks
                        - [Batch, SeqLen, FeatureLength] for non-flat tasks
            target: Ground-truth target values matching the prediction shape
        """
        if isinstance(pred_tuple, (list, tuple)):
            pred_mean = pred_tuple[0]
            var = pred_tuple[1]
        else:
            raise ValueError(
                "GaussianNLLLoss requires the model to output a tuple of [mean, variance]. "
                "Ensure your model's post-processing block generates probabilistic variances."
            )

        # Compute PyTorch Gaussian negative log-likelihood
        return self.nll_loss(pred_mean, target, var)


class DeterministicMSELoss(nn.Module):
    """
    Implements standard Mean Squared Error loss mapping:
    - If the model is probabilistic, evaluates solely on the predicted mean.
    - If the model is deterministic, evaluates on raw outputs.
    """
    def __init__(self):
        super(DeterministicMSELoss, self).__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, target) -> torch.Tensor:
        if isinstance(pred, (list, tuple)):
            # Probabilistic mode: extract only the predicted mean (index 0)
            pred_mean = pred[0]
        else:
            # Deterministic mode: evaluate on direct raw predictions
            pred_mean = pred
            
        return self.mse(pred_mean, target)


class RobustLossWrapper(nn.Module):
    """
    Unified loss wrapper that makes any loss function compatible with both
    probabilistic outputs [mean, variance] and standard deterministic outputs.
    It automatically handles 2-argument losses (MSE, L1) and 3-argument losses (GaussianNLL).
    """
    def __init__(self, base_loss):
        super(RobustLossWrapper, self).__init__()
        self.base_loss = base_loss

    def forward(self, pred, target):
        # Check if base loss is GaussianNLLLoss or our ProbabilisticGaussianNLLLoss wrapper
        is_gaussian_nll = isinstance(self.base_loss, nn.GaussianNLLLoss) or \
                          (hasattr(self.base_loss, "__class__") and self.base_loss.__class__.__name__ == "GaussianNLLLoss") or \
                          (hasattr(self.base_loss, "__class__") and self.base_loss.__class__.__name__ == "ProbabilisticGaussianNLLLoss")

        if is_gaussian_nll:
            if isinstance(pred, (list, tuple)):
                pred_mean = pred[0]
                var = pred[1]
            else:
                pred_mean = pred
                var = torch.zeros_like(pred_mean)
            
            if hasattr(self.base_loss, "nll_loss"):
                return self.base_loss.nll_loss(pred_mean, target, var)
            elif isinstance(self.base_loss, nn.GaussianNLLLoss):
                return self.base_loss(pred_mean, target, var)
            else:
                return nn.GaussianNLLLoss()(pred_mean, target, var)
        else:
            
            if isinstance(pred, (list, tuple)):
                pred_mean = pred[0]
            else:
                pred_mean = pred
            
            return self.base_loss(pred_mean, target)
