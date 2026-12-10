"""nnU-Net (version 2) trainer used for the LIDC-IDRI segmenter of the article.

It is the stock nnUNetTrainer with 250 epochs and one change: at every deep-supervision scale, the soft Dice term is
skipped when that scale's batch target contains no foreground, and the cross-entropy term is kept. With the stock
settings (no background class in the Dice term, batch Dice), the Dice term of an empty target can hold the network
in an all-background state; about 13% of the LIDC-IDRI training cases contain no nodule.

Use: copy this file into nnunetv2/training/nnUNetTrainer/ of an nnU-Net v2 installation and train with
    nnUNetv2_train 103 3d_fullres <fold> -tr nnUNetTrainer_250epochs_NoEmptyDice
after data_prep/lidc_export.py has written Dataset103_LIDC and its two-fold split (folds 0 and 1).
"""
import torch
from torch import nn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


class _NoEmptyDice(nn.Module):
    """Wraps nnU-Net's DC_and_CE_loss: cross-entropy always, Dice only when the target has foreground."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, net_output, target):
        ce = self.inner.ce(net_output, target[:, 0])
        if (target > 0).any():
            return self.inner.weight_ce * ce + self.inner.weight_dice * self.inner.dc(net_output, target)
        return self.inner.weight_ce * ce


class nnUNetTrainer_250epochs_NoEmptyDice(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250

    def _build_loss(self):
        loss = super()._build_loss()
        assert self.label_manager.ignore_label is None and not self.label_manager.has_regions
        if isinstance(loss, DeepSupervisionWrapper):
            loss.loss = _NoEmptyDice(loss.loss)
        else:
            loss = _NoEmptyDice(loss)
        return loss
