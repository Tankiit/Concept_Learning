"""
Shared Pipeline Utilities
=========================
Common plumbing for the pipeline scripts: device selection, perception
checkpoint loading (readers + prototype bank), cached-feature access,
region construction (ground-truth or predicted), and the single-image
perception-to-grounding routine shared by export/train/explain/evaluate.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np
import torch

from .data.cub import CUBDataset
from .data.attributes import active_vocabulary
from .perception.backbone import FrozenDINOBackbone, extract_backbone_features
from .perception.regions import Region, extract_part_regions, pool_region_features
from .perception.readers import PartDetector, AttributeReader, PerceptionOutput
from .perception.prototypes import AttributePrototypeBank
from .perception.patch_transform import PatchTransform
from .predicates.grounding import ground_perception_output

PERCEPTION_CHECKPOINT = "perception_checkpoint.pt"


def load_patch_transform(cache_dir: str) -> Optional[PatchTransform]:
    """
    Returns the patch transform (rotation, optionally whitened) stored in
    {cache_dir}/perception_checkpoint.pt by fit_perception.py, or None when the
    checkpoint is absent or was fitted on raw patches. The checkpoint is the
    single source of truth, so readers and features can never disagree on the
    embedding space.
    """
    ckpt_path = os.path.join(cache_dir, PERCEPTION_CHECKPOINT)
    if not os.path.exists(ckpt_path):
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("patch_transform") or ckpt.get("rotation")
    return PatchTransform.from_state_dict(state) if state else None


def pick_device() -> str:
    """cuda > mps > cpu, matching Apple Silicon local runs."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ImageSample:
    """A single raw image with no dataset metadata (no GT boxes, parts, or label).

    Lets perceive_sample run on any input image: region_mode must be
    "predicted" (the PartDetector supplies boxes/visibility from the CLS
    token), or "gt" with an empty part_boxes dict (only the whole-bird
    region grounds then).
    """
    sample_id: int = -1
    image: Any = None                      # PIL image, for evidence cards
    image_tensor: Any = None               # [3, H, W] preprocessed tensor
    label: int = -1
    species_name: Optional[str] = None
    part_boxes: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)
    part_visibilities: Dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def features_for_image(
    image_tensor: torch.Tensor,
    backbone: FrozenDINOBackbone,
    transform: Optional[PatchTransform] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Runs one raw image tensor [3, H, W] through the backbone and returns
    (cls_token [1, D], feature_map [1, D, H_g, W_g]). The train-fitted patch
    transform is applied to the feature map only; the CLS token stays raw
    (the PartDetector reads it in the backbone's original space).
    """
    feats = extract_backbone_features(backbone, image_tensor.unsqueeze(0))
    cls = feats["cls_token"].detach().float().cpu()
    fmap = feats["feature_map"].detach().float().cpu()
    if transform is not None:
        fmap = transform.transform_feature_map(fmap)
    return cls, fmap


def load_class_names(data_dir: str) -> Optional[List[str]]:
    """Reads the real 200 CUB class names from classes.txt, or None if absent."""
    classes_file = os.path.join(data_dir, "classes.txt")
    if not os.path.exists(classes_file):
        return None
    names: List[str] = []
    with open(classes_file, "r") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                name = parts[1].split(".", 1)[1] if parts[1][:3].isdigit() else parts[1]
                names.append(f"{int(parts[0]):03d}.{name}")
    return names or None


def build_backbone(cfg: dict, device: Optional[str] = None) -> FrozenDINOBackbone:
    return FrozenDINOBackbone(
        model_name=cfg["perception"]["backbone"],
        embedding_dim=cfg["perception"]["embedding_dim"],
        patch_size=cfg["perception"]["patch_size"],
        image_size=cfg["data"]["image_size"],
        device=device,
    )


def load_perception(
    cache_dir: str,
    embedding_dim: int = 384,
    device: str = "cpu",
    attributes=None,
) -> Tuple[PartDetector, AttributeReader, AttributePrototypeBank, Dict[str, Any]]:
    """
    Loads the fitted perception readers and prototype bank from
    {cache_dir}/perception_checkpoint.pt. Falls back to fresh (random)
    modules with an explicit warning when the checkpoint is missing, so
    smoke runs still work but silent-untrained reads are impossible.
    """
    ckpt_path = os.path.join(cache_dir, PERCEPTION_CHECKPOINT)
    meta: Dict[str, Any] = {"checkpoint_loaded": False, "path": ckpt_path}

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False) \
        if os.path.exists(ckpt_path) else None
    if ckpt is None:
        part_detector = PartDetector(embedding_dim=embedding_dim).to(device)
        attr_reader = AttributeReader(embedding_dim=embedding_dim, attributes=attributes).to(device)
        bank = AttributePrototypeBank(embedding_dim=embedding_dim, attributes=attributes)
        print(f"WARNING: no perception checkpoint at {ckpt_path}; using UNTRAINED readers.")
        return part_detector, attr_reader, bank, meta

    # Detector part ontology comes from the checkpoint (dataset-dependent)
    ckpt_parts = ckpt.get("part_names")
    if not ckpt_parts:
        n_ckpt = int(ckpt["part_detector"]["presence_head.2.weight"].shape[0])
        from .data.cub import CUB_PARTS as _PARTS
        ckpt_parts = _PARTS[:n_ckpt]
    part_detector = PartDetector(embedding_dim=embedding_dim, part_names=ckpt_parts).to(device)
    attr_reader = AttributeReader(embedding_dim=embedding_dim, attributes=attributes).to(device)
    bank = AttributePrototypeBank(embedding_dim=embedding_dim, attributes=attributes)
    part_detector.load_state_dict(ckpt["part_detector"])
    attr_reader.load_state_dict(ckpt["attr_reader"])
    if "prototype_bank" in ckpt:
        for attr_id, protos in ckpt["prototype_bank"].items():
            bank.prototypes[int(attr_id)] = protos.detach().float().cpu()
        if "prototype_meta" in ckpt and ckpt["prototype_meta"]:
            bank.metadata = {int(k): v for k, v in ckpt["prototype_meta"].items()}
        meta["prototypes_fitted"] = True
    part_detector.eval()
    attr_reader.eval()
    meta["checkpoint_loaded"] = True
    meta["train_metrics"] = ckpt.get("metrics", {})
    state = ckpt.get("patch_transform") or ckpt.get("rotation")
    meta["patch_transform"] = ("whiten" if state.get("whiten") else "rotate") if state else None
    return part_detector, attr_reader, bank, meta


class FeatureProvider:
    """
    Serves per-sample backbone features from the {split}_features.npz cache,
    computing them with the live backbone on cache misses when a dataset is
    supplied (the image comes from dataset[idx], so the exact cache-time
    transform is reproduced from the raw tensor).

    If the perception checkpoint carries a patch transform, get() returns the
    rotated (or whitened) feature map; the CLS token is left untouched (the PartDetector
    reads it raw). Pass transform=False to always get raw backbone features,
    or an explicit PatchTransform to override.
    """

    def __init__(
        self,
        cache_dir: str,
        split: str,
        backbone: Optional[FrozenDINOBackbone] = None,
        transform: Any = None,
        dataset: Any = None,
    ):
        self.cache_dir = cache_dir
        self.split = split
        self.backbone = backbone
        self.dataset = dataset
        if transform is None:
            transform = load_patch_transform(cache_dir)
        self.transform: Optional[PatchTransform] = transform or None
        if self.transform is not None:
            print(f"--> Patch transform '{self.transform.mode}' active (train mean + full-rank "
                  f"covariance eigenbasis{', unit variance per axis' if self.transform.whiten else ''})")
        self.index: Dict[int, int] = {}
        path = os.path.join(cache_dir, f"{split}_features.npz")
        self.has_cache = os.path.exists(path)
        if self.has_cache:
            d = np.load(path)
            self.cls_tokens = d["cls_tokens"]
            self.feature_maps = d["feature_maps"]
            self.sample_ids = d["sample_ids"]
            self.index = {int(sid): i for i, sid in enumerate(self.sample_ids)}
            print(f"--> Feature cache loaded: {path} ({len(self.sample_ids)} samples)")
        else:
            print(f"--> No feature cache at {path}; will use live backbone for every sample.")
        self._id_to_row: Optional[Dict[int, int]] = None
        self._live: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _dataset_index_for(self, sample_id: int) -> Optional[int]:
        """Maps sample_id -> dataset row via meta() when available (no image loads)."""
        if self._id_to_row is None:
            id_map: Dict[int, int] = {}
            has_meta = hasattr(self.dataset, "meta")
            for i in range(len(self.dataset)):
                sid = int(self.dataset.meta(i)[0]) if has_meta else int(self.dataset[i].sample_id)
                id_map[sid] = i
            self._id_to_row = id_map
        return self._id_to_row.get(int(sample_id))

    def get(self, sample_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (cls_token [1, D], feature_map [1, D, H, W])."""
        if self.has_cache and sample_id in self.index:
            i = self.index[sample_id]
            cls = torch.from_numpy(np.asarray(self.cls_tokens[i], dtype=np.float32)).unsqueeze(0)
            fmap = torch.from_numpy(np.asarray(self.feature_maps[i], dtype=np.float32)).unsqueeze(0)
            if self.transform is not None:
                fmap = self.transform.transform_feature_map(fmap)
            return cls, fmap
        if self.backbone is not None and self.dataset is not None:
            row = self._dataset_index_for(sample_id)
            if row is not None:
                if sample_id not in self._live:
                    sample = self.dataset[row]
                    self._live[int(sample_id)] = features_for_image(
                        sample.image_tensor, self.backbone, self.transform)
                cls, fmap = self._live[int(sample_id)]
                return cls, fmap
        if self.backbone is None:
            raise KeyError(
                f"sample {sample_id} not in {self.split} feature cache and no backbone provided"
            )
        raise KeyError(
            f"sample {sample_id} not in {self.split} feature cache; re-run cache_features.py "
            f"with a larger --limit or --split all, or pass a dataset to FeatureProvider "
            f"so the backbone can compute it live"
        )


def regions_for_sample(
    sample,
    region_mode: str,
    part_detector: PartDetector,
    cls_token: torch.Tensor,
) -> List[Region]:
    """
    Builds the grounding regions for one sample.

    region_mode:
      - "gt":        ground-truth CUB part boxes (oracle upper bound)
      - "predicted": PartDetector visibility/box predictions from the CLS token
    """
    if region_mode == "gt":
        return extract_part_regions(sample.part_boxes, sample.part_visibilities)
    if region_mode == "predicted":
        vis_preds, box_preds = part_detector(cls_token)
        return extract_part_regions(box_preds, vis_preds)
    raise ValueError(f"Unknown region mode: {region_mode!r} (expected 'gt' or 'predicted')")


@dataclass
class PerceiveResult:
    db: Any
    output: PerceptionOutput
    vis_preds: Dict[str, float]
    box_preds: Dict[str, Tuple[float, float, float, float]]
    regions: List[Region]


def perceive_sample(
    sample,
    provider: Optional[FeatureProvider],
    part_detector: PartDetector,
    attr_reader: AttributeReader,
    prototype_bank: AttributePrototypeBank,
    region_mode: str = "gt",
    probability_threshold: float = 0.5,
    include_relations: bool = False,
    attributes=None,
    features: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> PerceiveResult:
    """Runs the shared perception -> predicate-grounding step for one sample.

    `features` overrides provider.get(): pass the (cls_token, feature_map)
    pair from features_for_image() to perceive a raw image that belongs to
    no feature cache (provider may then be None).
    """
    from .data.cub import CANONICAL_BOUND_ATTRIBUTES
    if attributes is None:
        attributes = CANONICAL_BOUND_ATTRIBUTES
    if features is not None:
        cls_token, fmap = features
    else:
        if provider is None:
            raise ValueError("perceive_sample needs a provider or an explicit features pair")
        cls_token, fmap = provider.get(sample.sample_id)
    regions = regions_for_sample(sample, region_mode, part_detector, cls_token)
    # Whole-bird vocabulary entries ground on a full-image region (subject bird_0).
    # Added in every region mode: the PartDetector predicts only the 15 CUB parts,
    # never a "bird" part, so predicted mode would otherwise leave every
    # whole-bird attribute silently unobserved.
    if any(part == "bird" for _, part, _, _ in attributes):
        if not any(r.part_name == "bird" for r in regions):
            regions = regions + [Region(id="region_bird", part_name="bird",
                                        bbox=(0.0, 0.0, 1.0, 1.0), confidence=1.0)]
    pooled = pool_region_features(fmap, regions)
    attr_probs, proto_matches = attr_reader.predict_all(pooled, regions, prototype_bank)

    if region_mode == "predicted":
        vis_preds, box_preds = part_detector(cls_token)
        part_visibilities = vis_preds
    else:
        vis_preds, box_preds = part_detector(cls_token)
        part_visibilities = sample.part_visibilities
    part_visibilities = dict(part_visibilities)
    part_visibilities.setdefault("bird", 1.0)

    p_out = PerceptionOutput(
        sample_id=sample.sample_id,
        regions=regions,
        part_visibilities=part_visibilities,
        attribute_probabilities=attr_probs,
        prototype_matches=proto_matches,
        feature_embeddings=pooled,
    )
    db = ground_perception_output(
        p_out,
        probability_threshold=probability_threshold,
        include_relations=include_relations,
        species_name=sample.species_name,
        attributes=attributes,
    )
    return PerceiveResult(db=db, output=p_out, vis_preds=vis_preds, box_preds=box_preds, regions=regions)


def build_dataset(cfg: dict, split: str, limit: Optional[int] = None):
    """Constructs the configured dataset (CUB or CelebA) honoring mock policy
    and attribute set; returns a CUBSample-compatible Dataset."""
    data = cfg["data"]
    data_dir = data["data_dir"]
    if data.get("dataset") == "celeba":
        from .data.celeba import CelebADataset
        ms = data.get("max_samples", 0)
        if isinstance(ms, dict):
            ms = ms.get(split, 0)
        return CelebADataset(
            data_dir=data_dir,
            split={"train": "train", "test": "test"}.get(split, split),
            image_size=data["image_size"],
            target_attribute=data.get("target_attribute", "Male"),
            max_samples=ms or 0,
        )
    from .data.attributes import get_bound_attributes, vocabulary_cub_ids
    attribute_set = data.get("attribute_set", "canonical")
    has_attrs = os.path.exists(os.path.join(data_dir, "attributes.txt"))
    kwargs = {}
    if attribute_set != "canonical":
        kwargs = {
            "bound_attributes": get_bound_attributes(attribute_set, data_dir),
            "attribute_cub_ids": vocabulary_cub_ids(attribute_set, data_dir) if has_attrs else None,
        }
    from .data.cub import CUBDataset
    return CUBDataset(
        data_dir=data_dir,
        split=split,
        image_size=data["image_size"],
        use_mock_if_missing=data.get("use_mock_if_missing", True),
        num_mock_samples=limit if limit is not None else 120,
        **kwargs,
    )
