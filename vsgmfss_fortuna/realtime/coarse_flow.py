import torch
import torch.nn.functional as F
from ..gmflow.gmflow import GMFlow
from ..gmflow.matching import global_correlation_softmax
from ..gmflow.utils import feature_add_position, normalize_img


class CoarseFlow(GMFlow):
    """Bidirectional global GMFlow hints for source-resolution hardware refinement."""

    def forward(self, first, second):
        first, second = normalize_img(first, second)
        first_levels, second_levels = self.extract_feature(first, second)
        first, second = feature_add_position(
            first_levels[0], second_levels[0], 2, self.feature_channels
        )
        first, second = self.transformer(first, second, attn_num_splits=2)
        flow, _ = global_correlation_softmax(first, second, pred_bidir_flow=True)
        flow = self.feature_flow_attn(torch.cat((first, second)), flow)
        return (
            F.interpolate(flow, scale_factor=8, mode="bilinear", align_corners=True) * 8
        )
