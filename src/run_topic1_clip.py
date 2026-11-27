"""Topic 1: End-to-End CLIP Experiment Runner and Visualization Pipeline.

Executes:
1. Real 40-image dataset loading and L2-normalized Dual Encoder embedding extraction.
2. 3x3 Cosine Similarity Matrix between images and texts.
3. 8x8 Contrastive Learning Batch Matrix (InfoNCE Loss & Positive vs Negative pairs).
4. 2D Joint Representation Space Projection via PCA (Cross-modal clustering).
5. Text-to-Image & Image-to-Text Retrieval Evaluation (Recall@1, Recall@5, MRR).
6. Visual Top-5 Retrieval Grid for ranked query results.
7. Zero-Shot Classification & Prompt Sensitivity Analysis (Raw vs Template vs Ensemble).
8. Failure Case & Distractor Error Analysis.
9. Exports metrics to summary_metrics.json and retrieval_results.csv.
"""

import json
import os
import sys
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
import torch

from src.topic1_clip import (
    CLIPDualEncoder,
    build_zero_shot_weights,
    evaluate_zero_shot,
    run_image_to_text_retrieval,
    run_text_to_image_retrieval,
    symmetric_infonce_loss,
)
from src.topic1_dataset import ensure_topic1_dataset, load_topic1_dataset


OUTPUT_DIR = "output/topic1"


def set_clean_style():
    """Configure matplotlib with minimalist, publication-ready style supporting Vietnamese."""
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["figure.titlesize"] = 13


def plot_3x3_similarity_matrix(
    clip_encoder: CLIPDualEncoder,
    image_paths: Dict[str, str],
    output_path: str,
):
    """Generate Item 3 visualization: 3x3 Cosine Similarity Matrix."""
    sample_keys = ["img_dog_01", "img_bicycle_01", "img_pizza_01"]
    sample_imgs = [image_paths[k] for k in sample_keys]
    sample_texts = [
        "A golden retriever dog on grass",
        "A vintage bicycle parked by a wall",
        "A hot pepperoni pizza with cheese",
    ]
    img_labels = ["Chó (img_dog_01)", "Xe đạp (img_bicycle_01)", "Pizza (img_pizza_01)"]
    txt_labels = ["Văn bản 1: Chó", "Văn bản 2: Xe đạp", "Văn bản 3: Pizza"]

    img_embeds = clip_encoder.encode_images(sample_imgs)
    txt_embeds = clip_encoder.encode_texts(sample_texts)
    sim_matrix = clip_encoder.compute_similarity_matrix(img_embeds, txt_embeds).numpy()

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    cax = ax.imshow(sim_matrix, cmap="Blues", interpolation="nearest", vmin=0.0, vmax=0.40)
    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Độ tương đồng Cosine (Chuẩn hóa L2)", fontsize=10)

    # Annotate numeric values
    for i in range(3):
        for j in range(3):
            val = sim_matrix[i, j]
            color = "#FFFFFF" if val > 0.22 else "#111111"
            weight = "bold" if i == j else "normal"
            ax.text(
                j, i, f"{val:.4f}",
                ha="center", va="center",
                color=color, fontsize=11, fontweight=weight,
            )

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(txt_labels, rotation=15, ha="right")
    ax.set_yticklabels(img_labels)
    ax.set_xlabel("Vector biểu diễn Văn bản (Text Embeddings)", labelpad=10)
    ax.set_ylabel("Vector biểu diễn Hình ảnh (Image Embeddings)", labelpad=10)
    ax.set_title("Ma trận tương đồng Cosine 3x3 giữa ảnh và văn bản (CLIP ViT-B/32)", pad=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {output_path}")


def plot_contrastive_batch_matrix(
    clip_encoder: CLIPDualEncoder,
    category_sample_images: List[str],
    category_names: List[str],
    output_path: str,
) -> Dict[str, float]:
    """Generate Item 4 visualization: 8x8 Batch Contrastive Learning Matrix."""
    texts = [f"a photo of a {cat}." for cat in category_names]
    img_embeds = clip_encoder.encode_images(category_sample_images)
    txt_embeds = clip_encoder.encode_texts(texts)

    # Scaled matrix with learned temperature
    logit_scale = clip_encoder.model.logit_scale.exp().item()
    temperature = 1.0 / logit_scale
    total_loss, loss_i2t, loss_t2i, logits = symmetric_infonce_loss(
        img_embeds, txt_embeds, temperature=temperature
    )
    # Deterministic cyclic derangement so every image pairs with a wrong text label
    perm = torch.roll(torch.arange(len(category_names)), shifts=1)
    loss_shuffled, _, _, _ = symmetric_infonce_loss(
        img_embeds, txt_embeds[perm], temperature=temperature
    )
    unscaled_sim = torch.matmul(img_embeds, txt_embeds.t()).numpy()

    fig, ax = plt.subplots(figsize=(8.0, 7.0), dpi=300)
    cax = ax.imshow(unscaled_sim, cmap="coolwarm", interpolation="nearest", vmin=0.05, vmax=0.35)
    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Độ tương đồng Cosine", fontsize=10)

    # Annotate values and highlight diagonal
    b = len(category_names)
    for i in range(b):
        for j in range(b):
            val = unscaled_sim[i, j]
            is_diag = (i == j)
            color = "#111111" if (0.15 <= val <= 0.25) else "#FFFFFF"
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=color, fontsize=8.5,
                fontweight="bold" if is_diag else "normal",
            )
            if is_diag:
                rect = plt.Rectangle(
                    (j - 0.48, i - 0.48), 0.96, 0.96,
                    fill=False, edgecolor="#007700", linewidth=2.2, linestyle="-"
                )
                ax.add_patch(rect)

    ax.set_xticks(range(b))
    ax.set_yticks(range(b))
    ax.set_xticklabels(category_names, rotation=35, ha="right")
    ax.set_yticklabels(category_names)
    ax.set_xlabel("Batch Văn bản (8 danh mục)", labelpad=8)
    ax.set_ylabel("Batch Hình ảnh (8 danh mục)", labelpad=8)

    title_text = (
        f"Ma trận đối sánh 8x8 Contrastive Learning (Đường chéo dương vs Ngoài chéo âm)\n"
        f"InfoNCE Loss: {total_loss.item():.4f} (Ảnh->Văn bản: {loss_i2t.item():.4f}, Văn bản->Ảnh: {loss_t2i.item():.4f}, tau: {temperature:.4f})"
    )
    ax.set_title(title_text, pad=12, fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {output_path}")

    return {
        "contrastive_loss_total": round(float(total_loss.item()), 4),
        "contrastive_loss_i2t": round(float(loss_i2t.item()), 4),
        "contrastive_loss_t2i": round(float(loss_t2i.item()), 4),
        "contrastive_loss_shuffled": round(float(loss_shuffled.item()), 4),
        "shuffled_penalty_ratio": round(float(loss_shuffled.item() / total_loss.item()), 1),
        "temperature": round(temperature, 4),
        "logit_scale": round(logit_scale, 2),
    }


def plot_embedding_space_2d(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    image_categories: List[str],
    category_names: List[str],
    output_path: str,
):
    """Generate Item 5 visualization: 2D PCA of Joint Embedding Space."""
    img_np = image_embeds.numpy()
    txt_np = text_embeds.numpy()
    all_vectors = np.concatenate([img_np, txt_np], axis=0)

    pca = PCA(n_components=2, random_state=42)
    projected = pca.fit_transform(all_vectors)

    img_2d = projected[:len(img_np)]
    txt_2d = projected[len(img_np):]

    category_colors = {
        "dog": "#E41A1C",
        "cat": "#377EB8",
        "bicycle": "#4DAF4A",
        "car": "#984EA3",
        "beach": "#FF7F00",
        "mountain": "#A65628",
        "pizza": "#F781BF",
        "guitar": "#666666",
    }

    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=300)

    # Plot images (circles)
    for cat in category_names:
        mask = [c == cat for c in image_categories]
        sub_pts = img_2d[mask]
        ax.scatter(
            sub_pts[:, 0], sub_pts[:, 1],
            c=category_colors[cat], marker="o", s=65, alpha=0.85,
            edgecolors="#FFFFFF", linewidth=0.8,
            label=f"Image: {cat}",
        )

    # Plot text prototypes (stars)
    for idx, cat in enumerate(category_names):
        ax.scatter(
            txt_2d[idx, 0], txt_2d[idx, 1],
            c=category_colors[cat], marker="*", s=220, alpha=1.0,
            edgecolors="#111111", linewidth=1.2,
            label=f"Text: '{cat}'" if idx == 0 else "",
        )
        ax.annotate(
            f"Txt: {cat}",
            (txt_2d[idx, 0], txt_2d[idx, 1]),
            textcoords="offset points", xytext=(6, 6),
            fontsize=8.5, fontweight="bold", color=category_colors[cat],
        )

    var_ratio = pca.explained_variance_ratio_
    ax.set_xlabel(f"Thành phần chính 1 ({var_ratio[0]*100:.1f}% phương sai)")
    ax.set_ylabel(f"Thành phần chính 2 ({var_ratio[1]*100:.1f}% phương sai)")
    ax.set_title("Chiếu 2D Không gian biểu diễn đa phương thức chung (PCA)", pad=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Clean legend
    handles, labels = ax.get_legend_handles_labels()
    # Filter to 8 categories + star indicator
    star_proxy = plt.Line2D(
        [0], [0], marker="*", color="w", markerfacecolor="#111111",
        markeredgecolor="#111111", markersize=12, label="Văn bản đại diện (*)"
    )
    dot_proxy = plt.Line2D(
        [0], [0], marker="o", color="w", markerfacecolor="#111111",
        markeredgecolor="#111111", markersize=8, label="Vector hình ảnh (o)"
    )
    ax.legend(handles=[dot_proxy, star_proxy] + handles[:8], loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {output_path}")


def plot_retrieval_top5_grid(
    query_record: Dict[str, Any],
    image_paths_dict: Dict[str, str],
    output_path: str,
):
    """Generate Item 6 visualization: Visual Top-5 ranked retrieval results."""
    top5_ids = query_record["top5_image_ids"].split(",")
    relevant_set = set(query_record["relevant_image_ids"].split(","))

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.8), dpi=300)
    fig.suptitle(
        f"Truy xuất ảnh từ câu mô tả: '{query_record['query_text']}'\n"
        f"Độ khó: {query_record['difficulty'].upper()} | Danh mục: {query_record['target_category'].upper()} | Điểm MRR: {query_record['reciprocal_rank']}",
        fontsize=11, fontweight="bold", y=1.02
    )

    for rank_idx, img_id in enumerate(top5_ids, start=1):
        ax = axes[rank_idx - 1]
        img_path = image_paths_dict.get(img_id)
        if img_path and os.path.isfile(img_path):
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "Thiếu ảnh", ha="center", va="center")

        is_hit = (img_id in relevant_set)
        border_color = "#008800" if is_hit else "#CC0000"
        status_tag = "[TRÚNG]" if is_hit else "[SAI]"

        for spine in ax.spines.values():
            spine.set_color(border_color)
            spine.set_linewidth(3.0 if is_hit else 1.2)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"Hạng #{rank_idx}: {img_id}\n{status_tag}", fontsize=9, fontweight="bold" if is_hit else "normal")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {output_path}")


def plot_zero_shot_prompt_sensitivity(
    zero_shot_results: Dict[str, Any],
    category_names: List[str],
    output_path: str,
):
    """Generate Item 7 visualization: Zero-Shot Prompt Sensitivity & Confidence Analysis with 4 panels."""
    strategies = ["raw", "template", "ensemble", "sketch"]
    strat_labels = [
        "Chiến lược 1:\nTên thô (Raw)\n('{cls}')",
        "Chiến lược 2:\nKhuôn mẫu đơn\n('a photo of...')",
        "Chiến lược 3:\nEnsemble\n(7 Prompts)",
        "Chiến lược 4:\nLệch miền\n('sketch of...')",
    ]
    colors = ["#4A90E2", "#50E3C2", "#F5A623", "#9013FE"]

    accuracies = [zero_shot_results[s]["accuracy"] * 100 for s in strategies]
    top1_sims = [zero_shot_results[s]["mean_top1_similarity"] for s in strategies]
    confidences = [zero_shot_results[s]["mean_confidence"] for s in strategies]
    margins = [zero_shot_results[s]["mean_margin"] for s in strategies]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.0, 9.5), dpi=300)

    # Subplot 1: Độ chính xác Top-1
    bars1 = ax1.bar(range(len(strategies)), accuracies, color=colors, width=0.52, edgecolor="#333333", linewidth=0.8)
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax1.set_ylim(0, 115)
    ax1.set_xticks(range(len(strategies)))
    ax1.set_xticklabels(strat_labels, fontsize=8.5)
    ax1.set_ylabel("Độ chính xác Top-1 (%)", fontsize=10.5)
    ax1.set_title("1. Độ chính xác Zero-Shot (Top-1 Accuracy)", fontweight="bold", pad=10, fontsize=11.5)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Subplot 2: Điểm tương đồng Cosine Top-1 (Mean Top-1 Cosine Sim)
    bars2 = ax2.bar(range(len(strategies)), top1_sims, color=colors, width=0.52, edgecolor="#333333", linewidth=0.8)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.005, f"{h:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax2.set_ylim(0, 0.35)
    ax2.set_xticks(range(len(strategies)))
    ax2.set_xticklabels(strat_labels, fontsize=8.5)
    ax2.set_ylabel("Cosine Similarity trung bình", fontsize=10.5)
    ax2.set_title("2. Điểm tương đồng Cosine Top-1 (Sụt giảm ở Lệch miền)", fontweight="bold", pad=10, fontsize=11.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Subplot 3: Độ tự tin Softmax & Biên phân cách Cosine Margin
    x3 = np.arange(len(strategies))
    ax3_twin = ax3.twinx()
    bar_width = 0.32
    b_conf = ax3.bar(x3 - bar_width/2, confidences, width=bar_width, color="#4A90E2", edgecolor="#333333", label="Độ tự tin (%)")
    b_marg = ax3_twin.bar(x3 + bar_width/2, margins, width=bar_width, color="#F5A623", edgecolor="#333333", label="Biên phân cách")

    ax3.set_ylabel("Độ tự tin Softmax trung bình (%)", color="#1F4E79", fontsize=10.5)
    ax3_twin.set_ylabel("Biên phân cách Cosine (Top1 - Top2)", color="#B25900", fontsize=10.5)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["Raw", "Template", "Ensemble", "Sketch"], fontsize=9.0)
    ax3.set_ylim(95.0, 101.0)
    ax3_twin.set_ylim(0.04, 0.10)
    ax3.set_title("3. Độ tự tin & Biên phân cách phân lớp", fontweight="bold", pad=10, fontsize=11.5)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Subplot 4: Phân rã theo 8 danh mục thực tế
    x4 = np.arange(len(category_names))
    width4 = 0.25
    for idx, strat in enumerate(["raw", "template", "ensemble"]):
        per_class_vals = [zero_shot_results[strat]["per_class_accuracy"].get(c, 0.0) * 100 for c in category_names]
        strat_display = "Raw" if strat == "raw" else ("Template" if strat == "template" else "Ensemble")
        ax4.bar(x4 + idx * width4, per_class_vals, width4, label=strat_display, color=colors[idx], edgecolor="#333333", linewidth=0.6)

    ax4.set_xticks(x4 + width4)
    ax4.set_xticklabels(category_names, rotation=30, ha="right", fontsize=9.0)
    ax4.set_ylabel("Độ chính xác từng lớp (%)", fontsize=10.5)
    ax4.set_ylim(0, 120)
    ax4.set_title("4. Phân rã độ chính xác theo 8 danh mục", fontweight="bold", pad=10, fontsize=11.5)
    ax4.legend(loc="lower right", framealpha=0.9, fontsize=8.5)
    ax4.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {output_path}")


def plot_error_analysis_cases(
    retrieval_df: pd.DataFrame,
    image_paths_dict: Dict[str, str],
    output_path: str,
):
    """Generate Item 8 visualization: Failure case and distractor query analysis."""
    # Select distractor or hardest queries
    hard_cases = retrieval_df[retrieval_df["difficulty"] == "hard"].to_dict("records")
    if not hard_cases:
        hard_cases = retrieval_df.tail(2).to_dict("records")

    num_cases = min(2, len(hard_cases))
    fig, axes = plt.subplots(num_cases, 2, figsize=(8.5, 4.0 * num_cases), dpi=300)
    if num_cases == 1:
        axes = np.expand_dims(axes, 0)

    for r_idx in range(num_cases):
        case = hard_cases[r_idx]
        top1_id = case["top1_image_id"]
        rel_ids = case["relevant_image_ids"].split(",")
        gt_id = rel_ids[0]

        # Left: Top-1 Retrieved Image
        ax_left = axes[r_idx, 0]
        path_left = image_paths_dict.get(top1_id)
        if path_left and os.path.isfile(path_left):
            ax_left.imshow(Image.open(path_left).convert("RGB"))
        is_hit = case["hit_at_1"]
        ax_left.set_title(
            f"Ảnh xếp hạng Top-1: {top1_id} (Điểm sim: {case['top1_similarity']:.4f})\n{'[TRÚNG]' if is_hit else '[BỊ ĐÁNH LỪA]'}",
            fontsize=9.5, fontweight="bold", color="#007700" if is_hit else "#CC0000"
        )
        ax_left.axis("off")

        # Right: Ground Truth Reference Image
        ax_right = axes[r_idx, 1]
        path_right = image_paths_dict.get(gt_id)
        if path_right and os.path.isfile(path_right):
            ax_right.imshow(Image.open(path_right).convert("RGB"))
        ax_right.set_title(
            f"Ảnh mục tiêu đúng: {gt_id}\nCâu truy vấn: '{case['query_text']}'",
            fontsize=9.5, fontweight="bold", color="#111111"
        )
        ax_right.axis("off")

    fig.suptitle(
        "Phân tích trường hợp lỗi đối sánh & đánh lừa ngữ nghĩa (Truy vấn khó)",
        fontsize=11.5, fontweight="bold", y=0.99
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {output_path}")


def run_all_experiments():
    """Execute complete Topic 1 experiment pipeline."""
    set_clean_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Step 1: Ensuring Topic 1 dataset...")
    ensure_topic1_dataset()
    image_paths, metadata, queries = load_topic1_dataset()

    image_paths_dict = {rec["image_id"]: rec["file_path"] for rec in metadata}
    image_ids = [rec["image_id"] for rec in metadata]
    image_categories = [rec["category"] for rec in metadata]
    captions = [rec["source_caption"] for rec in metadata]
    category_names = sorted(list(set(image_categories)))

    print("Step 2: Initializing CLIP ViT-B/32 Dual Encoder...")
    clip_encoder = CLIPDualEncoder("openai/clip-vit-base-patch32")

    print(f"Step 3: Extracting L2-normalized image embeddings for {len(image_paths)} images...")
    image_embeds = clip_encoder.encode_images(image_paths)

    print("Step 4: Running 1-batch tensor forward trace...")
    trace_batch_images = image_paths[:4]
    trace_batch_texts = [f"a photo of a {c}." for c in image_categories[:4]]
    trace_info = clip_encoder.trace_batch_forward(trace_batch_images, trace_batch_texts)

    print("Step 5: Generating Item 3: 3x3 Cosine Similarity Matrix...")
    plot_3x3_similarity_matrix(
        clip_encoder, image_paths_dict,
        os.path.join(OUTPUT_DIR, "similarity_matrix_3x3.png"),
    )

    print("Step 6: Generating Item 4: 8x8 Contrastive Learning Batch Matrix...")
    cat_sample_images = [image_paths_dict[f"img_{cat}_01"] for cat in category_names]
    batch_loss_metrics = plot_contrastive_batch_matrix(
        clip_encoder, cat_sample_images, category_names,
        os.path.join(OUTPUT_DIR, "contrastive_batch_matrix.png"),
    )

    print("Step 7: Generating Item 5: 2D Embedding Space Projection...")
    cat_prototypes = [f"a photo of a {cat}." for cat in category_names]
    text_prototype_embeds = clip_encoder.encode_texts(cat_prototypes)
    plot_embedding_space_2d(
        image_embeds, text_prototype_embeds, image_categories, category_names,
        os.path.join(OUTPUT_DIR, "embedding_space_2d.png"),
    )

    print("Step 8: Evaluating Text-to-Image and Image-to-Text Retrieval...")
    query_texts = [q["query_text"] for q in queries]
    query_embeds = clip_encoder.encode_texts(query_texts)

    retrieval_df, t2i_metrics = run_text_to_image_retrieval(
        image_embeds, query_embeds, image_ids, queries, top_k=5
    )

    caption_embeds = clip_encoder.encode_texts(captions)
    _, i2t_metrics = run_image_to_text_retrieval(
        image_embeds, caption_embeds, image_ids, image_ids, top_k=5
    )

    csv_path = os.path.join(OUTPUT_DIR, "retrieval_results.csv")
    retrieval_df.to_csv(csv_path, index=False)
    print(f"[OK] Saved retrieval results table to {csv_path}")

    print("Step 9: Generating Item 6: Top-5 Visual Retrieval Grid...")
    sample_query_record = retrieval_df[retrieval_df["query_id"] == "Q05"].iloc[0].to_dict()
    plot_retrieval_top5_grid(
        sample_query_record, image_paths_dict,
        os.path.join(OUTPUT_DIR, "retrieval_top5_grid.png"),
    )

    print("Step 10: Evaluating Zero-Shot Classification (Raw, Template, Ensemble)...")
    zero_shot_results = evaluate_zero_shot(
        clip_encoder, image_embeds, category_names, image_categories
    )

    print("Step 11: Generating Item 7: Zero-Shot Prompt Sensitivity...")
    plot_zero_shot_prompt_sensitivity(
        zero_shot_results, category_names,
        os.path.join(OUTPUT_DIR, "zero_shot_prompt_sensitivity.png"),
    )

    print("Step 12: Generating Item 8: Failure Case & Distractor Analysis...")
    plot_error_analysis_cases(
        retrieval_df, image_paths_dict,
        os.path.join(OUTPUT_DIR, "error_analysis_cases.png"),
    )

    # Save summary metrics
    summary_metrics = {
        "model_architecture": "openai/clip-vit-base-patch32",
        "embedding_dimension": int(image_embeds.shape[-1]),
        "dataset_total_images": len(image_paths),
        "total_categories": len(category_names),
        "text_to_image_evaluation": t2i_metrics,
        "image_to_text_evaluation": i2t_metrics,
        "zero_shot_classification": {
            "strategy_raw": {
                "accuracy": zero_shot_results["raw"]["accuracy"],
                "mean_top1_similarity": zero_shot_results["raw"]["mean_top1_similarity"],
                "mean_confidence": zero_shot_results["raw"]["mean_confidence"],
                "mean_margin": zero_shot_results["raw"]["mean_margin"],
            },
            "strategy_template": {
                "accuracy": zero_shot_results["template"]["accuracy"],
                "mean_top1_similarity": zero_shot_results["template"]["mean_top1_similarity"],
                "mean_confidence": zero_shot_results["template"]["mean_confidence"],
                "mean_margin": zero_shot_results["template"]["mean_margin"],
            },
            "strategy_ensemble": {
                "accuracy": zero_shot_results["ensemble"]["accuracy"],
                "mean_top1_similarity": zero_shot_results["ensemble"]["mean_top1_similarity"],
                "mean_confidence": zero_shot_results["ensemble"]["mean_confidence"],
                "mean_margin": zero_shot_results["ensemble"]["mean_margin"],
            },
            "strategy_domain_shifted": {
                "accuracy": zero_shot_results["sketch"]["accuracy"],
                "mean_top1_similarity": zero_shot_results["sketch"]["mean_top1_similarity"],
                "mean_confidence": zero_shot_results["sketch"]["mean_confidence"],
                "mean_margin": zero_shot_results["sketch"]["mean_margin"],
            },
            "per_class_ensemble": zero_shot_results["ensemble"]["per_class_accuracy"],
        },
        "contrastive_learning_batch": batch_loss_metrics,
        "trace_intermediate_shapes": {
            "pixel_values_shape": trace_info["pixel_values_shape"],
            "vision_hidden_shape": trace_info["vision_hidden_shape"],
            "vision_projection_dim": trace_info["vision_projection_dim"],
            "input_ids_shape": trace_info["input_ids_shape"],
            "text_hidden_shape": trace_info["text_hidden_shape"],
            "text_projection_dim": trace_info["text_projection_dim"],
        },
    }

    metrics_path = os.path.join(OUTPUT_DIR, "summary_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2)
    print(f"[OK] Saved summary metrics to {metrics_path}")

    print("\n--- Topic 1 Experiment Pipeline Completed Successfully ---")
    print(f"Recall@1 (T2I): {t2i_metrics['text_to_image_recall_at_1'] * 100:.1f}%")
    print(f"Recall@5 (T2I): {t2i_metrics['text_to_image_recall_at_5'] * 100:.1f}%")
    print(f"MRR (T2I): {t2i_metrics['text_to_image_mrr']:.4f}")
    print(f"Zero-Shot Accuracy (Raw): {zero_shot_results['raw']['accuracy'] * 100:.1f}%")
    print(f"Zero-Shot Accuracy (Template): {zero_shot_results['template']['accuracy'] * 100:.1f}%")
    print(f"Zero-Shot Accuracy (Ensemble): {zero_shot_results['ensemble']['accuracy'] * 100:.1f}%")


if __name__ == "__main__":
    run_all_experiments()
