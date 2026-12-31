"""SCAR: state-conditioned shrinkage and decay for the differentiable ridge head."""
from yq_ml_alpha.models.online_calibration import CalibratedTransformer


class ScarDailyModel(CalibratedTransformer):
    @staticmethod
    def final_head(torch, nn, params):
        width = params["state_hidden"]
        head = nn.Sequential(nn.Linear(8, width), nn.Tanh(), nn.Linear(width, 2))
        # Start exactly at the calibrated MLRR solution.
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head
