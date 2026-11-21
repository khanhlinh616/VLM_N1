"""Topic 1: Vision-Language Models (VLMs) - Dual Encoder and Contrastive Learning.

This module provides:
1. CLIPDualEncoder: Pretrained CLIP model wrapper with L2-normalized image and text encoders.
2. symmetric_infonce_loss: Pure PyTorch implementation of the symmetric InfoNCE contrastive loss.
3. Text-to-Image and Image-to-Text retrieval evaluators (Recall@1, Recall@5, MRR).
4. Zero-shot classification with prompt engineering (Raw, Single Template, Multi-prompt Ensemble).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


PROMPT_TEMPLATES_ENSEMBLE = [
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a clear picture of a {}.",
    "an image showing a {}.",
    "a high quality photo of the {}.",
    "a photograph of the {}.",
    "a centered picture of a {}.",
]


def symmetric_infonce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    temperature: float = 0.07,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute symmetric InfoNCE loss between batch of image and text embeddings.

    Args:
        image_embeds: Tensor of shape (B, D), L2-normalized.
        text_embeds: Tensor of shape (B, D), L2-normalized.
        temperature: Softmax temperature parameter tau.

    Returns:
        Tuple of (total_loss, loss_i2t, loss_t2i, similarity_logits).
    """
    if image_embeds.shape != text_embeds.shape:
        raise ValueError(
            f"Shape mismatch: image_embeds {image_embeds.shape} vs text_embeds {text_embeds.shape}"
        )

    batch_size = image_embeds.size(0)
    device = image_embeds.device

    # Ensure L2 normalized
    image_norm = F.normalize(image_embeds, p=2, dim=-1)
    text_norm = F.normalize(text_embeds, p=2, dim=-1)

    # Scaled cosine similarity matrix: (B, B)
    logits = torch.matmul(image_norm, text_norm.t()) / float(temperature)

    targets = torch.arange(batch_size, device=device)

    # Image-to-text loss (rows)
    loss_i2t = F.cross_entropy(logits, targets)
    # Text-to-image loss (columns)
    loss_t2i = F.cross_entropy(logits.t(), targets)

    total_loss = (loss_i2t + loss_t2i) / 2.0
    return total_loss, loss_i2t, loss_t2i, logits


class CLIPDualEncoder:
    """Dual Encoder architecture wrapper utilizing pretrained CLIP."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
    ) -> None:
        """Initialize CLIP model and processor.

        Args:
            model_name: Hugging Face model hub identifier.
            device: 'cuda' or 'cpu'. If None, detects availability.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_name = model_name
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode_images(
        self,
        images: List[Union[Image.Image, str]],
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Extract L2-normalized image embeddings.

        Args:
            images: List of PIL Image objects or file paths.
            batch_size: Mini-batch size for inference.

        Returns:
            Normalized tensor of shape (N, 512).
        """
        pil_images = []
        for img in images:
            if isinstance(img, str):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB"))

        all_embeds = []
        with torch.no_grad():
            for i in range(0, len(pil_images), batch_size):
                chunk = pil_images[i : i + batch_size]
                inputs = self.processor(images=chunk, return_tensors="pt").to(self.device)
                features = self.model.get_image_features(**inputs)
                norm_features = F.normalize(features, p=2, dim=-1)
                all_embeds.append(norm_features.cpu())

        return torch.cat(all_embeds, dim=0)

    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
    ) -> torch.Tensor:
        """Extract L2-normalized text embeddings.

        Args:
            texts: List of text strings.
            batch_size: Mini-batch size for inference.

        Returns:
            Normalized tensor of shape (M, 512).
        """
        all_embeds = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i : i + batch_size]
                inputs = self.processor(
                    text=chunk,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                features = self.model.get_text_features(**inputs)
                norm_features = F.normalize(features, p=2, dim=-1)
                all_embeds.append(norm_features.cpu())

        return torch.cat(all_embeds, dim=0)

    def compute_similarity_matrix(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Compute cosine similarity matrix between image and text embeddings.

        Args:
            image_embeds: Normalized tensor of shape (N, D).
            text_embeds: Normalized tensor of shape (M, D).

        Returns:
            Cosine similarity matrix of shape (N, M).
        """
        img_norm = F.normalize(image_embeds, p=2, dim=-1)
        txt_norm = F.normalize(text_embeds, p=2, dim=-1)
        return torch.matmul(img_norm, txt_norm.t())

    def trace_batch_forward(
        self,
        images: List[Union[Image.Image, str]],
        texts: List[str],
    ) -> Dict[str, Any]:
        """Trace forward pass dimensions and representations across both branches.

        Args:
            images: Batch of B images.
            texts: Batch of B corresponding texts.

        Returns:
            Dictionary containing intermediate shapes and tensor statistics.
        """
        if len(images) != len(texts):
            raise ValueError("images and texts batches must have identical length for 1-to-1 trace.")

        pil_images = [
            Image.open(img).convert("RGB") if isinstance(img, str) else img.convert("RGB")
            for img in images
        ]

        with torch.no_grad():
            img_inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
            txt_inputs = self.processor(
                text=texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)

            vision_outputs = self.model.vision_model(**img_inputs)
            text_outputs = self.model.text_model(**txt_inputs)

            # Vision branch representations
            pixel_shape = list(img_inputs["pixel_values"].shape)
            vision_hidden_shape = list(vision_outputs.last_hidden_state.shape)
            pooled_vision = vision_outputs.pooler_output
            raw_img_feat = self.model.visual_projection(pooled_vision)
            norm_img_feat = F.normalize(raw_img_feat, p=2, dim=-1)

            # Text branch representations
            token_ids_shape = list(txt_inputs["input_ids"].shape)
            text_hidden_shape = list(text_outputs.last_hidden_state.shape)
            pooled_text = text_outputs.pooler_output
            raw_txt_feat = self.model.text_projection(pooled_text)
            norm_txt_feat = F.normalize(raw_txt_feat, p=2, dim=-1)

            # Temperature and logits
            logit_scale = self.model.logit_scale.exp().item()
            unscaled_sim = torch.matmul(norm_img_feat, norm_txt_feat.t())
            scaled_sim = unscaled_sim * logit_scale

            # Loss computation
            total_loss, loss_i2t, loss_t2i, _ = symmetric_infonce_loss(
                norm_img_feat, norm_txt_feat, temperature=1.0 / logit_scale
            )

        return {
            "batch_size": len(images),
            "pixel_values_shape": pixel_shape,
            "vision_hidden_shape": vision_hidden_shape,
            "vision_projection_dim": list(raw_img_feat.shape),
            "normalized_image_embed_shape": list(norm_img_feat.shape),
            "input_ids_shape": token_ids_shape,
            "text_hidden_shape": text_hidden_shape,
            "text_projection_dim": list(raw_txt_feat.shape),
            "normalized_text_embed_shape": list(norm_txt_feat.shape),
            "logit_scale": logit_scale,
            "cosine_similarity_matrix": unscaled_sim.cpu().numpy(),
            "scaled_similarity_matrix": scaled_sim.cpu().numpy(),
            "loss_total": float(total_loss.item()),
            "loss_image_to_text": float(loss_i2t.item()),
            "loss_text_to_image": float(loss_t2i.item()),
        }


def run_text_to_image_retrieval(
    image_embeds: torch.Tensor,
    query_embeds: torch.Tensor,
    image_ids: List[str],
    queries_metadata: List[Dict[str, Any]],
    top_k: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluate Text-to-Image retrieval across queries.

    Args:
        image_embeds: Tensor of shape (N, D).
        query_embeds: Tensor of shape (Q, D).
        image_ids: List of N image IDs.
        queries_metadata: List of Q query metadata dicts with 'query_id', 'query_text',
            'difficulty', and 'relevant_image_ids'.
        top_k: Max rank cutoff for Hit@K.

    Returns:
        Tuple of (results_dataframe, summary_metrics_dict).
    """
    # Similarity matrix: (Q, N) - each row is scores of all images for one query
    sim_matrix = torch.matmul(
        F.normalize(query_embeds, p=2, dim=-1),
        F.normalize(image_embeds, p=2, dim=-1).t(),
    ).cpu().numpy()

    records = []
    r1_hits = 0
    r5_hits = 0
    reciprocal_ranks = []

    for q_idx, q_meta in enumerate(queries_metadata):
        scores = sim_matrix[q_idx]
        sorted_indices = np.argsort(-scores)
        ranked_ids = [image_ids[idx] for idx in sorted_indices]
        ranked_scores = [float(scores[idx]) for idx in sorted_indices]

        relevant_set = set(q_meta["relevant_image_ids"])
        top1_id = ranked_ids[0]
        top1_score = ranked_scores[0]
        top5_ids = ranked_ids[:top_k]

        is_hit_1 = top1_id in relevant_set
        is_hit_5 = any(img_id in relevant_set for img_id in top5_ids)

        if is_hit_1:
            r1_hits += 1
        if is_hit_5:
            r5_hits += 1

        # Reciprocal rank (first relevant item rank)
        rr = 0.0
        for rank_1b, img_id in enumerate(ranked_ids, start=1):
            if img_id in relevant_set:
                rr = 1.0 / rank_1b
                break
        reciprocal_ranks.append(rr)

        records.append({
            "query_id": q_meta["query_id"],
            "query_text": q_meta["query_text"],
            "difficulty": q_meta.get("difficulty", "medium"),
            "target_category": q_meta.get("target_category", ""),
            "relevant_image_ids": ",".join(q_meta["relevant_image_ids"]),
            "top1_image_id": top1_id,
            "top1_similarity": round(top1_score, 4),
            "hit_at_1": is_hit_1,
            "top5_image_ids": ",".join(top5_ids),
            "hit_at_5": is_hit_5,
            "reciprocal_rank": round(rr, 4),
        })

    total_queries = len(queries_metadata)
    metrics = {
        "text_to_image_recall_at_1": round(r1_hits / total_queries, 4),
        "text_to_image_recall_at_5": round(r5_hits / total_queries, 4),
        "text_to_image_mrr": round(float(np.mean(reciprocal_ranks)), 4),
        "total_queries": total_queries,
    }

    df = pd.DataFrame(records)
    return df, metrics


def run_image_to_text_retrieval(
    image_embeds: torch.Tensor,
    caption_embeds: torch.Tensor,
    image_ids: List[str],
    caption_ids: List[str],
    top_k: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluate Image-to-Text retrieval (1-to-1 matching).

    Args:
        image_embeds: Tensor of shape (N, D).
        caption_embeds: Tensor of shape (N, D).
        image_ids: List of N image IDs.
        caption_ids: List of N caption identifiers (image_ids corresponding to captions).
        top_k: Top-K cutoff.

    Returns:
        Tuple of (dataframe, metrics_dict).
    """
    sim_matrix = torch.matmul(
        F.normalize(image_embeds, p=2, dim=-1),
        F.normalize(caption_embeds, p=2, dim=-1).t(),
    ).cpu().numpy()

    records = []
    r1_hits = 0
    r5_hits = 0
    reciprocal_ranks = []

    for i_idx, img_id in enumerate(image_ids):
        scores = sim_matrix[i_idx]
        sorted_indices = np.argsort(-scores)
        ranked_caption_ids = [caption_ids[idx] for idx in sorted_indices]

        is_hit_1 = (ranked_caption_ids[0] == img_id)
        is_hit_5 = (img_id in ranked_caption_ids[:top_k])

        if is_hit_1:
            r1_hits += 1
        if is_hit_5:
            r5_hits += 1

        rr = 0.0
        for rank_1b, cap_id in enumerate(ranked_caption_ids, start=1):
            if cap_id == img_id:
                rr = 1.0 / rank_1b
                break
        reciprocal_ranks.append(rr)

        records.append({
            "image_id": img_id,
            "top1_retrieved_id": ranked_caption_ids[0],
            "top1_similarity": round(float(scores[sorted_indices[0]]), 4),
            "hit_at_1": is_hit_1,
            "hit_at_5": is_hit_5,
            "reciprocal_rank": round(rr, 4),
        })

    n = len(image_ids)
    metrics = {
        "image_to_text_recall_at_1": round(r1_hits / n, 4),
        "image_to_text_recall_at_5": round(r5_hits / n, 4),
        "image_to_text_mrr": round(float(np.mean(reciprocal_ranks)), 4),
        "total_images": n,
    }
    return pd.DataFrame(records), metrics


def build_zero_shot_weights(
    clip_encoder: CLIPDualEncoder,
    class_names: List[str],
    strategy: str = "template",
) -> torch.Tensor:
    """Build normalized classifier weights for zero-shot classification.

    Args:
        clip_encoder: CLIPDualEncoder instance.
        class_names: List of class names (e.g. ['dog', 'cat', ...]).
        strategy: 'raw', 'template', or 'ensemble'.

    Returns:
        Classifier weights tensor of shape (num_classes, 512), L2-normalized.
    """
    if strategy == "raw":
        texts = [cls_name for cls_name in class_names]
        weights = clip_encoder.encode_texts(texts)
        return F.normalize(weights, p=2, dim=-1)

    if strategy == "template":
        texts = [f"a photo of a {cls_name}." for cls_name in class_names]
        weights = clip_encoder.encode_texts(texts)
        return F.normalize(weights, p=2, dim=-1)

    if strategy == "ensemble":
        class_weights = []
        for cls_name in class_names:
            prompts = [tmpl.format(cls_name) for tmpl in PROMPT_TEMPLATES_ENSEMBLE]
            prompt_embeds = clip_encoder.encode_texts(prompts)
            # Average across templates then re-normalize
            mean_embed = prompt_embeds.mean(dim=0, keepdim=True)
            norm_embed = F.normalize(mean_embed, p=2, dim=-1)
            class_weights.append(norm_embed)
        return torch.cat(class_weights, dim=0)

    if strategy == "sketch":
        texts = [f"a black and white sketch of a {cls_name}." for cls_name in class_names]
        weights = clip_encoder.encode_texts(texts)
        return F.normalize(weights, p=2, dim=-1)

    raise ValueError(f"Unknown strategy: {strategy}. Expected 'raw', 'template', 'ensemble', or 'sketch'.")


def evaluate_zero_shot(
    clip_encoder: CLIPDualEncoder,
    image_embeds: torch.Tensor,
    class_names: List[str],
    ground_truth_categories: List[str],
) -> Dict[str, Any]:
    """Evaluate zero-shot classification across Raw, Template, Ensemble, and Domain-shifted strategies.

    Computes:
    - Accuracy (%)
    - Mean Softmax Confidence (%)
    - Mean Cosine Margin (Top-1 sim - Top-2 sim)
    - Per-class accuracy breakdown

    Args:
        clip_encoder: CLIPDualEncoder instance.
        image_embeds: Tensor of shape (N, 512).
        class_names: List of unique class names.
        ground_truth_categories: List of length N matching image_embeds.

    Returns:
        Dictionary with metrics for each strategy and predictions.
    """
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    true_indices = np.array([class_to_idx[cat] for cat in ground_truth_categories])

    strategies = ["raw", "template", "ensemble", "sketch"]
    results = {}

    logit_scale = float(clip_encoder.model.logit_scale.exp().item())

    for strat in strategies:
        weights = build_zero_shot_weights(clip_encoder, class_names, strategy=strat)
        # Compute cosine similarities: (N, num_classes)
        sims = torch.matmul(
            F.normalize(image_embeds, p=2, dim=-1),
            weights.t(),
        ).cpu().numpy()

        pred_indices = np.argmax(sims, axis=1)
        correct_mask = (pred_indices == true_indices)
        accuracy = float(np.mean(correct_mask))

        # Margin: Top-1 similarity - Top-2 similarity
        sorted_sims = np.sort(sims, axis=1)[:, ::-1]
        margins = sorted_sims[:, 0] - sorted_sims[:, 1]
        mean_margin = float(np.mean(margins))
        mean_top1_sim = float(np.mean(sorted_sims[:, 0]))

        # Softmax confidence using model's learned logit_scale
        probs = F.softmax(torch.tensor(sims) * logit_scale, dim=-1).numpy()
        confs = np.max(probs, axis=1) * 100.0
        mean_conf = float(np.mean(confs))

        # Per-class accuracy
        per_class = {}
        for c_idx, c_name in enumerate(class_names):
            mask = (true_indices == c_idx)
            if np.sum(mask) > 0:
                per_class[c_name] = round(float(np.mean(pred_indices[mask] == c_idx)), 4)

        results[strat] = {
            "accuracy": round(accuracy, 4),
            "mean_top1_similarity": round(mean_top1_sim, 4),
            "mean_confidence": round(mean_conf, 2),
            "mean_margin": round(mean_margin, 4),
            "correct_count": int(np.sum(correct_mask)),
            "total_count": len(true_indices),
            "per_class_accuracy": per_class,
            "predicted_classes": [class_names[idx] for idx in pred_indices],
        }

    return results
