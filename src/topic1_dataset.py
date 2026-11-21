"""Topic 1: Dataset Management Module for Vision-Language Models.

This module automates the download, caching, and loading of 40 real photographic
images across 8 real-world categories (5 images each), together with structured
ground-truth metadata and 10 stratified retrieval queries.
"""

import io
import json
import os
import sys
import urllib.request
from typing import Any, Dict, List, Tuple
from PIL import Image


# 40 Real Photographic Image Specifications (8 Categories x 5 Images)
DATASET_SPECS = [
    # Category 1: Dog
    {
        "image_id": "img_dog_01",
        "filename": "img_dog_01.jpg",
        "category": "dog",
        "source_caption": "A golden retriever dog sitting alertly outdoors on green grass.",
        "url": "https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=500&q=80",
    },
    {
        "image_id": "img_dog_02",
        "filename": "img_dog_02.jpg",
        "category": "dog",
        "source_caption": "A cute small dog wearing a cozy knit outfit resting indoors.",
        "url": "https://images.unsplash.com/photo-1583511655857-d19b40a7a54e?w=500&q=80",
    },
    {
        "image_id": "img_dog_03",
        "filename": "img_dog_03.jpg",
        "category": "dog",
        "source_caption": "A focused dog portrait with warm sunlight on brown fur.",
        "url": "https://images.unsplash.com/photo-1537151625747-768eb6cf92b2?w=500&q=80",
    },
    {
        "image_id": "img_dog_04",
        "filename": "img_dog_04.jpg",
        "category": "dog",
        "source_caption": "A playful puppy sitting on asphalt looking at the camera.",
        "url": "https://images.unsplash.com/photo-1517849845537-4d257902454a?w=500&q=80",
    },
    {
        "image_id": "img_dog_05",
        "filename": "img_dog_05.jpg",
        "category": "dog",
        "source_caption": "A white and golden dog in a grassy park setting.",
        "url": "https://images.unsplash.com/photo-1552053831-71594a27632d?w=500&q=80",
    },
    # Category 2: Cat
    {
        "image_id": "img_cat_01",
        "filename": "img_cat_01.jpg",
        "category": "cat",
        "source_caption": "Close-up portrait of a ginger domestic cat with vibrant eyes.",
        "url": "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=500&q=80",
    },
    {
        "image_id": "img_cat_02",
        "filename": "img_cat_02.jpg",
        "category": "cat",
        "source_caption": "A beautiful tabby cat lying comfortably on a wooden surface.",
        "url": "https://images.unsplash.com/photo-1573865526739-10659fec78a5?w=500&q=80",
    },
    {
        "image_id": "img_cat_03",
        "filename": "img_cat_03.jpg",
        "category": "cat",
        "source_caption": "A domestic cat wearing trendy glasses in a quirky portrait.",
        "url": "https://images.unsplash.com/photo-1533738363-b7f9aef128ce?w=500&q=80",
    },
    {
        "image_id": "img_cat_04",
        "filename": "img_cat_04.jpg",
        "category": "cat",
        "source_caption": "An alert gray cat looking sideways with focused attention.",
        "url": "https://images.unsplash.com/photo-1561948955-570b270e7c36?w=500&q=80",
    },
    {
        "image_id": "img_cat_05",
        "filename": "img_cat_05.jpg",
        "category": "cat",
        "source_caption": "A relaxed cat stretching lazily in warm morning light.",
        "url": "https://images.unsplash.com/photo-1495360010541-f48722b34f7d?w=500&q=80",
    },
    # Category 3: Bicycle
    {
        "image_id": "img_bicycle_01",
        "filename": "img_bicycle_01.jpg",
        "category": "bicycle",
        "source_caption": "A vintage road bicycle parked against a textured rustic wall.",
        "url": "https://images.unsplash.com/photo-1485965120184-e220f721d03e?w=500&q=80",
    },
    {
        "image_id": "img_bicycle_02",
        "filename": "img_bicycle_02.jpg",
        "category": "bicycle",
        "source_caption": "A rugged mountain bike geared up on a scenic outdoor trail.",
        "url": "https://images.unsplash.com/photo-1532298229144-0ec0c57515c7?w=500&q=80",
    },
    {
        "image_id": "img_bicycle_03",
        "filename": "img_bicycle_03.jpg",
        "category": "bicycle",
        "source_caption": "An urban commuter bicycle resting beside a modern city street.",
        "url": "https://images.unsplash.com/photo-1507035895480-2b3156c31fc8?w=500&q=80",
    },
    {
        "image_id": "img_bicycle_04",
        "filename": "img_bicycle_04.jpg",
        "category": "bicycle",
        "source_caption": "A classic city cruiser bicycle parked near architectural arches.",
        "url": "https://images.unsplash.com/photo-1576435728678-68d0fbf94e91?w=500&q=80",
    },
    {
        "image_id": "img_bicycle_05",
        "filename": "img_bicycle_05.jpg",
        "category": "bicycle",
        "source_caption": "A stylish yellow bicycle parked on an urban pavement.",
        "url": "https://images.unsplash.com/photo-1571068316344-75bc76f77890?w=500&q=80",
    },
    # Category 4: Car
    {
        "image_id": "img_car_01",
        "filename": "img_car_01.jpg",
        "category": "car",
        "source_caption": "A sleek modern sports car parked on an open highway asphalt.",
        "url": "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=500&q=80",
    },
    {
        "image_id": "img_car_02",
        "filename": "img_car_02.jpg",
        "category": "car",
        "source_caption": "A classic vintage automobile with polished chrome details.",
        "url": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=500&q=80",
    },
    {
        "image_id": "img_car_03",
        "filename": "img_car_03.jpg",
        "category": "car",
        "source_caption": "A modern muscle car with striking body lines and dark trim.",
        "url": "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=500&q=80",
    },
    {
        "image_id": "img_car_04",
        "filename": "img_car_04.jpg",
        "category": "car",
        "source_caption": "An aggressive high performance sports car parked outdoors.",
        "url": "https://images.unsplash.com/photo-1542282088-72c9c27ed0cd?w=500&q=80",
    },
    {
        "image_id": "img_car_05",
        "filename": "img_car_05.jpg",
        "category": "car",
        "source_caption": "A luxury sedan automobile on a city road during dusk.",
        "url": "https://images.unsplash.com/photo-1502877338535-766e1452684a?w=500&q=80",
    },
    # Category 5: Beach
    {
        "image_id": "img_beach_01",
        "filename": "img_beach_01.jpg",
        "category": "beach",
        "source_caption": "A tropical sandy beach with turquoise ocean waves under sunshine.",
        "url": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=500&q=80",
    },
    {
        "image_id": "img_beach_02",
        "filename": "img_beach_02.jpg",
        "category": "beach",
        "source_caption": "A peaceful coastline with gentle turquoise water and golden sand.",
        "url": "https://images.unsplash.com/photo-1520454974749-611b7248ffdb?w=500&q=80",
    },
    {
        "image_id": "img_beach_03",
        "filename": "img_beach_03.jpg",
        "category": "beach",
        "source_caption": "White sand dunes bordering the deep blue ocean along the coast.",
        "url": "https://images.unsplash.com/photo-1509233725247-49e657c54213?w=500&q=80",
    },
    {
        "image_id": "img_beach_04",
        "filename": "img_beach_04.jpg",
        "category": "beach",
        "source_caption": "Sunny tropical paradise with palm trees and calm sea water.",
        "url": "https://images.unsplash.com/photo-1519046904884-53103b34b206?w=500&q=80",
    },
    {
        "image_id": "img_beach_05",
        "filename": "img_beach_05.jpg",
        "category": "beach",
        "source_caption": "A scenic sandy beach coastline receding toward distant cliffs.",
        "url": "https://images.unsplash.com/photo-1473496169904-658ba7c44d8a?w=500&q=80",
    },
    # Category 6: Mountain
    {
        "image_id": "img_mountain_01",
        "filename": "img_mountain_01.jpg",
        "category": "mountain",
        "source_caption": "Dramatic jagged mountain peak rising against a dramatic cloudy sky.",
        "url": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=500&q=80",
    },
    {
        "image_id": "img_mountain_02",
        "filename": "img_mountain_02.jpg",
        "category": "mountain",
        "source_caption": "Snow-capped alpine mountain summit illuminated under cold starry sky.",
        "url": "https://images.unsplash.com/photo-1519681393784-d120267933ba?w=500&q=80",
    },
    {
        "image_id": "img_mountain_03",
        "filename": "img_mountain_03.jpg",
        "category": "mountain",
        "source_caption": "Rugged rocky mountain landscape with sharp ridges and deep valleys.",
        "url": "https://images.unsplash.com/photo-1486870591958-9b9d0d1dda99?w=500&q=80",
    },
    {
        "image_id": "img_mountain_04",
        "filename": "img_mountain_04.jpg",
        "category": "mountain",
        "source_caption": "Sunlight breaking across high mountain peaks and evergreen forests.",
        "url": "https://images.unsplash.com/photo-1454496522488-7a8e488e8606?w=500&q=80",
    },
    {
        "image_id": "img_mountain_05",
        "filename": "img_mountain_05.jpg",
        "category": "mountain",
        "source_caption": "Serene mountain valley with towering granite rocks reflected in lake water.",
        "url": "https://images.unsplash.com/photo-1506744038136-46273834b3fb?w=500&q=80",
    },
    # Category 7: Pizza
    {
        "image_id": "img_pizza_01",
        "filename": "img_pizza_01.jpg",
        "category": "pizza",
        "source_caption": "A hot baked pepperoni pizza with bubbly melted mozzarella cheese.",
        "url": "https://images.unsplash.com/photo-1513104890138-7c749659a591?w=500&q=80",
    },
    {
        "image_id": "img_pizza_02",
        "filename": "img_pizza_02.jpg",
        "category": "pizza",
        "source_caption": "A wood-fired pizza with fresh toppings and herbs on rustic wood.",
        "url": "https://images.unsplash.com/photo-1544982503-9f984c14501a?w=500&q=80",
    },
    {
        "image_id": "img_pizza_03",
        "filename": "img_pizza_03.jpg",
        "category": "pizza",
        "source_caption": "A cheesy pizza served on a wooden board with crust charred to perfection.",
        "url": "https://images.unsplash.com/photo-1593560708920-61dd98c46a4e?w=500&q=80",
    },
    {
        "image_id": "img_pizza_04",
        "filename": "img_pizza_04.jpg",
        "category": "pizza",
        "source_caption": "Fresh Italian Margherita pizza with basil leaves and tomato sauce.",
        "url": "https://images.unsplash.com/photo-1574071318508-1cdbab80d002?w=500&q=80",
    },
    {
        "image_id": "img_pizza_05",
        "filename": "img_pizza_05.jpg",
        "category": "pizza",
        "source_caption": "A whole gourmet pizza loaded with cheese slices and seasonings.",
        "url": "https://images.unsplash.com/photo-1534308983496-4fabb1a015ee?w=500&q=80",
    },
    # Category 8: Guitar
    {
        "image_id": "img_guitar_01",
        "filename": "img_guitar_01.jpg",
        "category": "guitar",
        "source_caption": "An acoustic wooden guitar resting indoors on a stand.",
        "url": "https://images.unsplash.com/photo-1510915361894-db8b60106cb1?w=500&q=80",
    },
    {
        "image_id": "img_guitar_02",
        "filename": "img_guitar_02.jpg",
        "category": "guitar",
        "source_caption": "An electric guitar on a concert stage bathed in dramatic stage lighting.",
        "url": "https://images.unsplash.com/photo-1525201548942-d8732f6617a0?w=500&q=80",
    },
    {
        "image_id": "img_guitar_03",
        "filename": "img_guitar_03.jpg",
        "category": "guitar",
        "source_caption": "Close-up detail of guitar body, strings, and wooden craftsmanship.",
        "url": "https://images.unsplash.com/photo-1564186763535-ebb21ef5277f?w=500&q=80",
    },
    {
        "image_id": "img_guitar_04",
        "filename": "img_guitar_04.jpg",
        "category": "guitar",
        "source_caption": "A classic solid-body electric guitar placed against a dark background.",
        "url": "https://images.unsplash.com/photo-1550291652-6ea9114a47b1?w=500&q=80",
    },
    {
        "image_id": "img_guitar_05",
        "filename": "img_guitar_05.jpg",
        "category": "guitar",
        "source_caption": "Headstock and tuning pegs of a musical string instrument.",
        "url": "https://images.unsplash.com/photo-1511671782779-c97d3d27a1d4?w=500&q=80",
    },
]


# 10 Stratified Retrieval Queries with Ground Truth
RETRIEVAL_QUERIES = [
    # 4 Easy Queries (Clear primary object and context)
    {
        "query_id": "Q01",
        "query_text": "a cute domestic dog outdoors",
        "difficulty": "easy",
        "target_category": "dog",
        "relevant_image_ids": ["img_dog_01", "img_dog_02", "img_dog_03", "img_dog_04", "img_dog_05"],
        "rationale": "Direct object match for canine pets in outdoor or natural settings.",
    },
    {
        "query_id": "Q02",
        "query_text": "a feline domestic cat portrait",
        "difficulty": "easy",
        "target_category": "cat",
        "relevant_image_ids": ["img_cat_01", "img_cat_02", "img_cat_03", "img_cat_04", "img_cat_05"],
        "rationale": "Clear feline category match targeting close portrait shots of cats.",
    },
    {
        "query_id": "Q03",
        "query_text": "a hot baked pepperoni pizza with cheese",
        "difficulty": "easy",
        "target_category": "pizza",
        "relevant_image_ids": ["img_pizza_01", "img_pizza_02", "img_pizza_03", "img_pizza_04", "img_pizza_05"],
        "rationale": "Specific food category match with standard toppings.",
    },
    {
        "query_id": "Q04",
        "query_text": "a high mountain peak landscape",
        "difficulty": "easy",
        "target_category": "mountain",
        "relevant_image_ids": ["img_mountain_01", "img_mountain_02", "img_mountain_03", "img_mountain_04", "img_mountain_05"],
        "rationale": "Broad nature landscape targeting mountainous topography.",
    },
    # 3 Medium Queries (Specific attributes: color, location, material)
    {
        "query_id": "Q05",
        "query_text": "a vintage bicycle parked against a wall",
        "difficulty": "medium",
        "target_category": "bicycle",
        "relevant_image_ids": ["img_bicycle_01", "img_bicycle_04"],
        "rationale": "Requires distinguishing parked vintage city bicycles from trail mountain bikes.",
    },
    {
        "query_id": "Q06",
        "query_text": "tropical beach with turquoise ocean water and sand",
        "difficulty": "medium",
        "target_category": "beach",
        "relevant_image_ids": ["img_beach_01", "img_beach_02", "img_beach_03", "img_beach_04"],
        "rationale": "Combines coastal water color and sandy shore attributes.",
    },
    {
        "query_id": "Q07",
        "query_text": "an acoustic wooden guitar resting indoors",
        "difficulty": "medium",
        "target_category": "guitar",
        "relevant_image_ids": ["img_guitar_01", "img_guitar_03"],
        "rationale": "Specifies acoustic wooden instrument vs electric stage gear.",
    },
    # 3 Hard / Distractor Queries (Subtle details or potential cross-category confusion)
    {
        "query_id": "Q08",
        "query_text": "an electric guitar on stage under concert lights",
        "difficulty": "hard",
        "target_category": "guitar",
        "relevant_image_ids": ["img_guitar_02", "img_guitar_04"],
        "rationale": "Distinguishes amplified electric guitars in concert lighting from acoustic wooden guitars.",
    },
    {
        "query_id": "Q09",
        "query_text": "a modern motor vehicle on open asphalt road",
        "difficulty": "hard",
        "target_category": "car",
        "relevant_image_ids": ["img_car_01", "img_car_04", "img_car_05"],
        "rationale": "Semantic distractor test: vehicle on road can potentially distract with bicycle on road.",
    },
    {
        "query_id": "Q10",
        "query_text": "a mountain valley with clear reflection in lake water",
        "difficulty": "hard",
        "target_category": "mountain",
        "relevant_image_ids": ["img_mountain_05"],
        "rationale": "Requires fine-grained visual attention to water reflection of mountains, avoiding dry rocky peaks.",
    },
]


def ensure_topic1_dataset(data_dir: str = "data/dataset_topic1") -> Dict[str, Any]:
    """Ensure that the 40 real photographic images and ground truth JSON files exist.

    If not already downloaded, fetches the images from verified public sources,
    resizes to standard resolution (if needed), saves to disk, and generates
    metadata.json and queries_ground_truth.json.

    Args:
        data_dir: Base directory for Topic 1 dataset.

    Returns:
        Dictionary summarizing dataset status and paths.
    """
    images_dir = os.path.join(data_dir, "images")
    metadata_path = os.path.join(data_dir, "metadata.json")
    queries_path = os.path.join(data_dir, "queries_ground_truth.json")

    os.makedirs(images_dir, exist_ok=True)

    # Check if all 40 images already exist
    all_exist = True
    for item in DATASET_SPECS:
        img_path = os.path.join(images_dir, item["filename"])
        if not os.path.isfile(img_path) or os.path.getsize(img_path) < 1024:
            all_exist = False
            break

    if all_exist and os.path.isfile(metadata_path) and os.path.isfile(queries_path):
        print(f"[OK] Topic 1 dataset already exists and verified ({len(DATASET_SPECS)} images).")
        return {
            "status": "cached",
            "images_dir": images_dir,
            "metadata_path": metadata_path,
            "queries_path": queries_path,
            "total_images": len(DATASET_SPECS),
        }

    print(f"Downloading Topic 1 dataset ({len(DATASET_SPECS)} real photographs across 8 categories)...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    metadata_records = []
    for idx, item in enumerate(DATASET_SPECS, start=1):
        target_path = os.path.join(images_dir, item["filename"])
        if not os.path.isfile(target_path) or os.path.getsize(target_path) < 1024:
            print(f"[{idx:02d}/{len(DATASET_SPECS)}] Fetching {item['image_id']} ({item['category']})...")
            req = urllib.request.Request(item["url"], headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            # Ensure minimum dimension >= 224
            if img.width < 224 or img.height < 224:
                scale = max(224 / img.width, 224 / img.height)
                new_size = (int(img.width * scale), int(img.height * scale))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            img.save(target_path, "JPEG", quality=90)
        else:
            img = Image.open(target_path)

        metadata_records.append({
            "image_id": item["image_id"],
            "filename": item["filename"],
            "file_path": target_path.replace("\\", "/"),
            "category": item["category"],
            "source_caption": item["source_caption"],
            "width": img.width,
            "height": img.height,
        })

    # Save metadata.json
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2)

    # Save queries_ground_truth.json
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(RETRIEVAL_QUERIES, f, indent=2)

    print(f"[OK] Successfully saved {len(metadata_records)} image records to {metadata_path}")
    print(f"[OK] Successfully saved {len(RETRIEVAL_QUERIES)} queries to {queries_path}")

    return {
        "status": "downloaded",
        "images_dir": images_dir,
        "metadata_path": metadata_path,
        "queries_path": queries_path,
        "total_images": len(metadata_records),
    }


def load_topic1_dataset(
    data_dir: str = "data/dataset_topic1",
) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load Topic 1 images metadata and queries.

    Args:
        data_dir: Base directory for Topic 1 dataset.

    Returns:
        Tuple of (image_paths, metadata_list, queries_list).
    """
    metadata_path = os.path.join(data_dir, "metadata.json")
    queries_path = os.path.join(data_dir, "queries_ground_truth.json")

    if not os.path.isfile(metadata_path) or not os.path.isfile(queries_path):
        ensure_topic1_dataset(data_dir)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    image_paths = [rec["file_path"] for rec in metadata]
    return image_paths, metadata, queries


if __name__ == "__main__":
    ensure_topic1_dataset()
