"""
Explainable AI utilities for the ViT-UNet model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def attention_rollout(attn_maps, discard_ratio: float = 0.0, head_fusion: str = "mean") -> np.ndarray:
    assert len(attn_maps) > 0, "no attention maps provided"

    device = attn_maps[0].device
    n_tokens = attn_maps[0].shape[-1]
    result = torch.eye(n_tokens, device=device)

    for attn in attn_maps:
        if head_fusion == "mean":
            a = attn.mean(dim=1)
        elif head_fusion == "max":
            a = attn.max(dim=1).values
        elif head_fusion == "min":
            a = attn.min(dim=1).values
        else:
            raise ValueError(head_fusion)

        if discard_ratio > 0:
            flat = a.view(a.size(0), -1)
            k = int(flat.size(-1) * discard_ratio)
            if k > 0:
                _, idx = flat.topk(k, dim=-1, largest=False)
                flat.scatter_(-1, idx, 0)
            a = flat.view_as(a)

        eye = torch.eye(n_tokens, device=device).unsqueeze(0)
        a = a + eye
        a = a / a.sum(dim=-1, keepdim=True)

        result = a[0] @ result

    cls_to_patches = result[0, 1:]
    gs = int(cls_to_patches.numel() ** 0.5)

    heat = cls_to_patches.reshape(gs, gs).cpu().numpy()
    heat -= heat.min()
    heat /= heat.max() + 1e-8

    return heat


class ViTGradCAM:
    """
    Grad-CAM-style localization.

    Important:
    In this ViT-UNet, classification uses CLS token.
    The decoder feature map may not receive classification gradients.
    So this implementation safely falls back to segmentation heatmap
    when Grad-CAM gradients are None.
    """

    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None

        target_module = model.decoder.project
        self._h1 = target_module.register_forward_hook(self._save_activation)
        self._h2 = target_module.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        out = self.model(x)
        logits = out["cls_logits"]

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

        score = logits[0, class_idx]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            seg = torch.sigmoid(out["seg_logits"])
            seg = F.interpolate(
                seg,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            cam = seg.squeeze().detach().cpu().numpy()
            cam -= cam.min()
            cam /= cam.max() + 1e-8
            return cam, class_idx, probs

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().detach().cpu().numpy()
        cam -= cam.min()
        cam /= cam.max() + 1e-8

        return cam, class_idx, probs

    def remove(self):
        self._h1.remove()
        self._h2.remove()


def input_saliency(model, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
    model.eval()

    x = x.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)

    out = model(x)
    logits = out["cls_logits"]

    if class_idx is None:
        class_idx = int(logits.argmax(dim=1).item())

    score = logits[0, class_idx]
    score.backward()

    sal = x.grad.detach().abs().max(dim=1)[0].squeeze().cpu().numpy()
    sal -= sal.min()
    sal /= sal.max() + 1e-8

    return sal


def upscale_heatmap(heat: np.ndarray, target_hw):
    t = torch.from_numpy(heat).float().unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=target_hw, mode="bicubic", align_corners=False)

    out = t.squeeze().numpy()
    out -= out.min()
    out /= out.max() + 1e-8

    return out


def explain(model, x: torch.Tensor):
    model.eval()

    with torch.enable_grad():
        out_attn = model(x, return_attn=True)

        seg_logits = out_attn["seg_logits"]
        cls_logits = out_attn["cls_logits"]
        attn_maps = out_attn["attn_maps"]

        probs_tensor = F.softmax(cls_logits, dim=1)
        pred_idx = int(probs_tensor.argmax(dim=1).item())
        probs = probs_tensor.detach().cpu().numpy()[0]

        if attn_maps and len(attn_maps) > 0:
            rollout_small = attention_rollout(attn_maps)
            rollout = upscale_heatmap(rollout_small, x.shape[-2:])
        else:
            rollout = np.zeros(x.shape[-2:], dtype=np.float32)

        cam_module = ViTGradCAM(model)
        try:
            gradcam, pred_idx, probs = cam_module(x, pred_idx)
        finally:
            cam_module.remove()

        saliency = input_saliency(model, x, pred_idx)

        seg_prob = torch.sigmoid(seg_logits)
        seg_mask = (seg_prob > 0.5).float()
        seg_mask_np = seg_mask.squeeze().detach().cpu().numpy().astype(np.uint8)

    return {
        "rollout": rollout,
        "gradcam": gradcam,
        "saliency": saliency,
        "prediction": pred_idx,
        "probs": probs,
        "seg_mask": seg_mask_np,
    }