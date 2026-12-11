"""Distillation losses: Hinton KD and Decoupled KD (DKD, Zhao et al., CVPR 2022).

DKD splits the Hinton KL term into a target-class part (TCKD: the binary "target vs rest"
distribution) and a non-target part (NCKD: the distribution over the 99 other classes), and
weights them separately: loss = alpha * TCKD + beta * NCKD, both scaled by T^2.
"""
import torch
import torch.nn.functional as F


def hinton_kd(logits, t_logits, T):
    """T^2 * KL(teacher_T || student_T), batch mean."""
    return F.kl_div(F.log_softmax(logits / T, 1), F.log_softmax(t_logits / T, 1),
                    reduction="batchmean", log_target=True) * T * T


def _binary_log_probs(log_p, gt_mask):
    """log [p_target, 1 - p_target] per row, computed in log space (stable near p = 1)."""
    log_pt = (log_p * gt_mask).sum(1)
    log_rest = torch.logsumexp(log_p.masked_fill(gt_mask.bool(), float("-inf")), 1)
    return torch.stack([log_pt, log_rest], 1)


def dkd(logits, t_logits, target, T, alpha, beta):
    """Returns (alpha * TCKD + beta * NCKD, TCKD, NCKD), each T^2-scaled batch means."""
    gt = F.one_hot(target, logits.size(1)).to(logits.dtype)
    log_s, log_t = F.log_softmax(logits / T, 1), F.log_softmax(t_logits / T, 1)
    tckd = F.kl_div(_binary_log_probs(log_s, gt), _binary_log_probs(log_t, gt),
                    reduction="batchmean", log_target=True) * T * T
    # Non-target classes only: drop the target logit, renormalise over the rest.
    big = torch.finfo(logits.dtype).min / 4
    log_s_nt = F.log_softmax(logits / T + gt * big, 1)
    log_t_nt = F.log_softmax(t_logits / T + gt * big, 1)
    keep = 1 - gt
    nckd = (keep * log_t_nt.exp() * (log_t_nt - log_s_nt)).sum(1).mean() * T * T
    return alpha * tckd + beta * nckd, tckd, nckd
