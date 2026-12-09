"""Input-image -> concept-hierarchy chain: features_for_image, provider
live compute on cache miss, and perceive_sample on a raw ImageSample."""

import os
import types

import numpy as np
import pytest
import torch

from grounded_vision.perception.backbone import FrozenDINOBackbone
from grounded_vision.perception.patch_transform import PatchTransform
from grounded_vision.perception.readers import AttributeReader, PartDetector
from grounded_vision.pipeline import (
    PERCEPTION_CHECKPOINT,
    FeatureProvider,
    ImageSample,
    features_for_image,
    perceive_sample,
)
from grounded_vision.reasoning.features import FeatureCompiler, RepresentationMode
from grounded_vision.reasoning.tree_head import CertifiableTreeHead

VOCAB = [(0, "beak", "bill_color", "black"), (1, "bird", "wing_color", "blue")]
IMG = 56  # 4 mock patches per side at patch_size 14


def _backbone(seed=0):
    torch.manual_seed(seed)
    return FrozenDINOBackbone(model_name="mock", embedding_dim=16, patch_size=14,
                              image_size=IMG, force_mock=True)


def _tiny_dataset(seed=1):
    torch.manual_seed(seed)
    samples = {100 + i: types.SimpleNamespace(
        sample_id=100 + i,
        image_tensor=torch.randn(3, IMG, IMG),
        label=i % 2) for i in range(3)}

    class TinyDataset:
        def __len__(self):
            return len(samples)

        def meta(self, i):
            sid = 100 + i
            return sid, {}, {}, None

        def __getitem__(self, i):
            return samples[100 + i]

    return TinyDataset(), samples


def test_features_for_image_applies_transform_keeps_cls_raw():
    backbone = _backbone()
    torch.manual_seed(2)
    fmaps = torch.randn(8, 16, 4, 4).numpy().astype(np.float32)
    tr = PatchTransform(whiten=True, eps_rel=1e-6).fit_feature_maps(fmaps)

    img = torch.randn(3, IMG, IMG)
    cls, fmap = features_for_image(img, backbone, tr)
    assert cls.shape == (1, 16) and fmap.shape == (1, 16, 4, 4)

    raw_cls, raw_fmap = features_for_image(img, backbone)
    # CLS untouched by the transform; map equals transform of the raw map
    assert torch.allclose(cls, raw_cls)
    assert torch.allclose(fmap, tr.transform_feature_map(raw_fmap), atol=1e-5)


def test_provider_computes_live_on_cache_miss(tmp_path):
    backbone = _backbone()
    dataset, samples = _tiny_dataset()
    torch.manual_seed(3)
    tr = PatchTransform().fit_feature_maps(
        torch.randn(8, 16, 4, 4).numpy().astype(np.float32))
    torch.save({"patch_transform": tr.state_dict()},
               os.path.join(tmp_path, PERCEPTION_CHECKPOINT))

    provider = FeatureProvider(str(tmp_path), "train", backbone=backbone,
                               dataset=dataset)
    assert not provider.has_cache
    cls, fmap = provider.get(101)
    assert cls.shape == (1, 16) and fmap.shape == (1, 16, 4, 4)
    # identical to a direct features_for_image call on the same image
    exp_cls, exp_fmap = features_for_image(samples[101].image_tensor, backbone, tr)
    assert torch.allclose(cls, exp_cls)
    assert torch.allclose(fmap, exp_fmap, atol=1e-6)
    # memoized second call returns the same tensors
    cls2, fmap2 = provider.get(101)
    assert torch.allclose(cls, cls2) and torch.allclose(fmap, fmap2)
    # an id absent from the dataset still raises
    with pytest.raises(KeyError):
        provider.get(999)


def test_perceive_sample_from_raw_image_builds_hierarchy():
    backbone = _backbone()
    torch.manual_seed(4)
    part_detector = PartDetector(embedding_dim=16,
                                 part_names=["beak", "breast"])
    attr_reader = AttributeReader(embedding_dim=16, attributes=VOCAB)
    img = torch.randn(3, IMG, IMG)
    cls, fmap = features_for_image(img, backbone)

    sample = ImageSample(sample_id=-1, image_tensor=img)
    result = perceive_sample(
        sample, None, part_detector, attr_reader, None,
        region_mode="predicted", probability_threshold=0.5,
        attributes=VOCAB, features=(cls, fmap),
    )
    # detector regions + the always-present whole-bird region
    assert any(r.part_name == "bird" for r in result.regions)
    assert any(r.part_name == "beak" for r in result.regions)
    # has_part fact per region, bound-attribute facts for observed parts only
    assert sum(1 for f in result.db.facts.values()
               if f.predicate == "has_part") == len(result.regions)
    for f in result.db.facts.values():
        if f.predicate_type.value == "has_attribute" or f.attribute is not None:
            assert f.truth_value == (f.confidence >= 0.5)

    # ternary compile -> trained tree -> decision path with named features
    compiler = FeatureCompiler(mode=RepresentationMode.BOUND, attributes=VOCAB)
    x = compiler.compile_database(result.db, use_probabilities=False)
    assert set(np.unique(x)) <= {-1.0, 0.0, 1.0}
    rng = np.random.RandomState(0)
    X = rng.choice([-1.0, 0.0, 1.0], size=(40, compiler.num_features)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    tree = CertifiableTreeHead(max_depth=3, feature_names=compiler.feature_names,
                               class_names=["a", "b"]).fit(X, y)
    steps = tree.get_decision_path(x)
    assert len(steps) >= 1
    assert all(s.feature_name in compiler.feature_names for s in steps)
