"""TEACH's balanced critic input branches; upstream residual trunk is unchanged.

Copied from TEACH flashsac_vel_flat.EncoderDoubleCritic. Keep this adapter out
of flashsac_upstream so the vendored network and layer hashes remain verifiable.
"""

import torch
from .flashsac_upstream.network import FlashSACDoubleCritic
from .flashsac_upstream.layer import EnsembleUnitBatchNorm, EnsembleUnitLinear


class EncoderDoubleCritic(FlashSACDoubleCritic):
    """FlashSAC double critic with optional linear state/action projections before fusion.

    Upstream feeds `cat(state, action)` into one UnitBatchNorm whose scale and bias are
    renormalized to sqrt(d) after every update, so every input dimension draws on one fixed
    budget. With VAIC's 1187-dim state the 23 action inputs lose that competition: measured on
    a converged run, the action's share of the first layer had fallen to 0.15x its value at
    initialization (its BatchNorm scale 0.235 against the state's 0.761). Raising the action's
    share by shrinking the state alone does not survive training, because the two still share
    one budget. Projecting both branches to balanced feature counts removes that dimensional
    imbalance at the original FlashSAC fusion BatchNorm.

    State is normalized before its projection because it contains raw observations with mixed
    scales. Action is already bounded by tanh, so it is projected directly. ReLU after each
    projection turns the widened branches into nonlinear features; there is deliberately no
    branch-output BatchNorm because the original FlashSAC embedder immediately after concatenation
    supplies BN -> unit linear. The original residual trunk remains unchanged.
    """

    def __init__(
        self, num_blocks, input_dim, hidden_dim, num_bins, min_v, max_v, num_qs=2, *,
        state_dim, state_feature_dim=None, action_feature_dim=None,
    ):
        action_dim = input_dim - state_dim
        state_out = state_feature_dim or state_dim
        action_out = action_feature_dim or action_dim
        super().__init__(num_blocks, state_out + action_out, hidden_dim, num_bins, min_v, max_v, num_qs)
        self.state_norm = self.state_projection = None
        if state_feature_dim:
            self.state_norm = EnsembleUnitBatchNorm(num_qs, state_dim)
            self.state_projection = EnsembleUnitLinear(num_qs, state_dim, state_feature_dim)
        self.action_projection = None
        if action_feature_dim:
            self.action_projection = EnsembleUnitLinear(num_qs, action_dim, action_feature_dim)

    def forward(self, observations, actions, training):
        s = observations.unsqueeze(0).expand(self.num_qs, -1, -1)  # [num_qs, B, state_dim]
        if self.state_projection is not None:
            s = torch.relu(self.state_projection(self.state_norm(s, training)))
        a = actions.unsqueeze(0).expand(self.num_qs, -1, -1)
        if self.action_projection is not None:
            a = torch.relu(self.action_projection(a))
        x = self.embedder(torch.cat((s, a), dim=-1), training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        return self.predictor(x, training)
