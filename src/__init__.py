"""Gói mã nguồn thực nghiệm và kiến trúc Vision-Language Model (VLM / LVM).

Các module chính:
- vlm_model: Định nghĩa kiến trúc RealisticMiniVLM, VisionEncoder, MLPProjector, VLMDecoderLayer.
- vlm_utils: Các hàm tiện ích xử lý ảnh mẫu, trích xuất patch, LoRALinear, từ vựng và benchmark POPE.
- topic1_clip: Kiến trúc Dual Encoder CLIP (ViT-B/32), InfoNCE Loss, truy xuất và phân loại Zero-shot.
- topic1_dataset: Quản lý tập dữ liệu thực nghiệm 40 ảnh thực tế, metadata và câu truy vấn ground truth.
- run_topic1_clip: Pipeline thực nghiệm toàn trình và trực quan hóa cho Topic 1.
"""

from .vlm_model import RealisticMiniVLM, VisionEncoder, MLPProjector, VLMDecoderLayer
from .vlm_utils import (
    VOCAB,
    ID2WORD,
    text_to_ids,
    ids_to_text,
    create_sample_image,
    extract_patches,
    LoRALinear,
    get_pope_benchmark_data,
    get_controlled_benchmark_results,
)
from .topic1_clip import (
    CLIPDualEncoder,
    symmetric_infonce_loss,
    run_text_to_image_retrieval,
    run_image_to_text_retrieval,
    build_zero_shot_weights,
    evaluate_zero_shot,
)
from .topic1_dataset import (
    ensure_topic1_dataset,
    load_topic1_dataset,
    DATASET_SPECS,
    RETRIEVAL_QUERIES,
)

__all__ = [
    # Cấu trúc gốc (RealisticMiniVLM & tiện ích)
    "RealisticMiniVLM",
    "VisionEncoder",
    "MLPProjector",
    "VLMDecoderLayer",
    "VOCAB",
    "ID2WORD",
    "text_to_ids",
    "ids_to_text",
    "create_sample_image",
    "extract_patches",
    "LoRALinear",
    "get_pope_benchmark_data",
    "get_controlled_benchmark_results",
    # Mở rộng Topic 1 (CLIP Dual Encoder & Retrieval)
    "CLIPDualEncoder",
    "symmetric_infonce_loss",
    "run_text_to_image_retrieval",
    "run_image_to_text_retrieval",
    "build_zero_shot_weights",
    "evaluate_zero_shot",
    "ensure_topic1_dataset",
    "load_topic1_dataset",
    "DATASET_SPECS",
    "RETRIEVAL_QUERIES",
]
