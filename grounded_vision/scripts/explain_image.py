"""
Script: explain_image.py
========================
Input-image entry point of the grounded_vision pipeline: takes ANY image
file (no CUB metadata needed) and walks the complete chain to the concept
hierarchy:

    raw image -> eval transform -> frozen backbone -> train-fitted patch
    transform -> PartDetector regions (predicted) -> RoI pooling ->
    attribute readers + prototypes -> grounded FactDatabase (bird -> parts
    -> attributes, three-valued with provenance) -> compiled ternary
    features -> trained certifiable tree head -> prediction + decision
    path -> certified sufficient reason -> verbalized explanation.

Requires a fitted perception checkpoint and a trained tree head in the
config's cache_dir (fit_perception.py, train_head.py).
"""

from __future__ import annotations
import os
import json
import argparse
import pickle
import yaml
import numpy as np
import torch
from PIL import Image as PILImage

from grounded_vision.pipeline import (
    active_vocabulary,
    build_backbone,
    features_for_image,
    load_patch_transform,
    load_perception,
    perceive_sample,
    ImageSample,
)
from grounded_vision.data.cub import get_cub_transforms
from grounded_vision.reasoning.features import FeatureCompiler, RepresentationMode
from grounded_vision.explanations.pyxai_backend import PyXAIBackend
from grounded_vision.explanations.evidence import EvidenceResolver
from grounded_vision.language.templates import (
    verbalize_sufficient_explanation,
    ExplanationTemplateGenerator,
)
from grounded_vision.language.checks import ExplanationAuditor


def build_hierarchy_report(result, class_names, pred_class):
    """bird -> parts -> attributes, straight from the grounded FactDatabase."""
    facts_by_subject: dict = {}
    for fact in result.db.facts.values():
        facts_by_subject.setdefault(fact.subject_id, []).append(fact)
    parts = {}
    for ent in result.db.entities.values():
        if getattr(ent, "part_name", None) and ent.id != "bird_0":
            parts[ent.id] = ent.part_name

    hierarchy = {"bird": {"species_hint": getattr(result.db.entities.get("bird_0"), "species_name", None),
                          "facts": [], "parts": {}}}
    for fact in facts_by_subject.get("bird_0", []):
        hierarchy["bird"]["facts"].append({
            "predicate": fact.predicate,
            "attribute": fact.attribute,
            "value": str(fact.value),
            "confidence": round(float(fact.confidence), 4),
            "truth": bool(fact.truth_value),
        })
    for part_id, part_name in parts.items():
        region = next((r for r in result.regions if f"part_{r.part_name}_0" == part_id), None)
        entry = {"part": part_name,
                 "bbox": list(region.bbox) if region else None,
                 "visibility": round(float(region.confidence), 4) if region else None,
                 "attributes": []}
        for fact in facts_by_subject.get(part_id, []):
            prov = fact.provenance
            entry["attributes"].append({
                "attribute": fact.attribute,
                "value": str(fact.value),
                "confidence": round(float(fact.confidence), 4),
                "truth": bool(fact.truth_value),
                "prototype_id": prov.prototype_id if prov else None,
                "prototype_similarity": round(float(prov.prototype_similarity), 4)
                if prov is not None and prov.prototype_similarity is not None else None,
            })
        hierarchy["bird"]["parts"][part_id] = entry
    hierarchy["predicted_class"] = class_names[pred_class] if pred_class < len(class_names) else str(pred_class)
    return hierarchy


def main():
    parser = argparse.ArgumentParser(
        description="Any input image -> grounded concept hierarchy -> certified explanation.")
    parser.add_argument("--config", type=str, default="configs/cub_bound.yaml")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image file")
    parser.add_argument("--regions", type=str, default="predicted", choices=["predicted", "gt"],
                        help="A raw image has no GT boxes; 'gt' only grounds the whole bird.")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    cache_dir = cfg["data"]["cache_dir"]
    model_path = os.path.join(cache_dir, "tree_head.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"{model_path} not found. The concept hierarchy needs a trained head: "
            f"python scripts/train_head.py --config {args.config}")

    mode_str = cfg["experiment"].get("representation", "bound")
    mode = RepresentationMode(mode_str)
    attributes = active_vocabulary(cfg)
    compiler = FeatureCompiler(mode=mode, attributes=attributes)
    threshold = cfg["predicates"].get("probability_threshold", 0.5)

    # 1. Image -> tensor (ImageNet eval transform, no random flip)
    image = PILImage.open(args.image).convert("RGB")
    tfm = get_cub_transforms(cfg["data"]["image_size"], is_train=False)
    image_tensor = tfm(image)

    # 2. Backbone + train-fitted patch transform (single source of truth:
    #    the perception checkpoint)
    backbone = build_backbone(cfg)
    transform = load_patch_transform(cache_dir)
    if transform is not None:
        print(f"--> Patch transform '{transform.mode}' applied (from perception checkpoint)")
    cls_token, fmap = features_for_image(image_tensor, backbone, transform)

    # 3. Perception checkpoint -> readers + prototype bank
    embed_dim = cfg["perception"]["embedding_dim"]
    part_detector, attr_reader, prototype_bank, pmeta = load_perception(
        cache_dir, embed_dim, attributes=attributes)
    if not pmeta["checkpoint_loaded"]:
        raise FileNotFoundError(
            f"no perception checkpoint in {cache_dir}; run fit_perception.py first "
            f"(explaining an image with untrained readers would produce noise, "
            f"not concepts)")

    # 4. Regions -> pooling -> readers -> grounded FactDatabase
    sample = ImageSample(sample_id=-1, image=image, image_tensor=image_tensor)
    result = perceive_sample(
        sample, None, part_detector, attr_reader, prototype_bank,
        region_mode=args.regions,
        probability_threshold=threshold,
        include_relations=(mode == RepresentationMode.RELATIONAL),
        attributes=attributes,
        features=(cls_token, fmap),
    )
    db = result.db

    # 5. Compile + predict with the trained tree head
    x = compiler.compile_database(db, use_probabilities=False)
    with open(model_path, "rb") as f:
        saved = pickle.load(f)
    tree_head = saved["tree_head"]
    class_names = saved.get("class_names") or list(range(cfg["data"]["num_classes"]))
    pred_class = int(tree_head.predict(x.reshape(1, -1))[0])
    pred_species = (class_names[pred_class] if pred_class < len(class_names) else str(pred_class))

    # 6. Certified sufficient reason + evidence + verbalization
    backend = PyXAIBackend(tree_head)
    suff_exp = backend.explain_sufficient(x, pred_class, sample_id=sample.sample_id)
    contrast_exp = backend.explain_contrastive(x, pred_class, sample_id=sample.sample_id)
    resolver = EvidenceResolver(db, raw_image=image)
    evidence_cards = resolver.resolve_sufficient_explanation(suff_exp)
    nl_text = verbalize_sufficient_explanation(suff_exp, evidence_cards, style="scientific")
    report = ExplanationAuditor().audit(nl_text, suff_exp, db)

    # 7. Report
    hierarchy = build_hierarchy_report(result, class_names, pred_class)
    print("=" * 70)
    print(f"INPUT IMAGE: {args.image}")
    print(f"PREDICTED CLASS: {pred_species}")
    print(f"VERIFICATION STATUS: {suff_exp.certificate.status.value.upper()}")
    print("-" * 70)
    print("CONCEPT HIERARCHY (bird -> parts -> attributes):")
    bird = hierarchy["bird"]
    print(f"  bird_0 (species hint: {bird['species_hint'] or 'none — raw image'})")
    for f in bird["facts"]:
        print(f"    [bird] {f['predicate']} {f['attribute']}={f['value']} "
              f"conf={f['confidence']:.2f} truth={f['truth']}")
    for part_id, entry in bird["parts"].items():
        vis = f"{entry['visibility']:.2f}" if entry["visibility"] is not None else "?"
        bbox = (f" bbox={tuple(round(b, 2) for b in entry['bbox'])}"
                if entry["bbox"] else "")
        print(f"    {part_id} [{entry['part']}] vis={vis}{bbox}")
        for a in entry["attributes"]:
            proto = (f" proto={a['prototype_id']}({a['prototype_similarity']:.2f})"
                     if a["prototype_id"] else "")
            print(f"      {a['attribute']}={a['value']} conf={a['confidence']:.2f} "
                  f"truth={a['truth']}{proto}")
    print("-" * 70)
    print("DECISION PATH:")
    for step in tree_head.get_decision_path(x):
        print(f"  {step.condition_str}  (observed: {step.value:+.1f})")
    print("-" * 70)
    print("MINIMAL SUFFICIENT CONDITIONS:")
    for i, c in enumerate(suff_exp.conditions):
        print(f"  [{i+1}] {c.condition_str} (observed: {c.observed_value:.2f})")
    print("-" * 70)
    if contrast_exp is not None:
        contrast_name = (class_names[contrast_exp.contrast_class]
                         if contrast_exp.contrast_class < len(class_names)
                         else str(contrast_exp.contrast_class))
        contrast_text = ExplanationTemplateGenerator().generate_contrastive_explanation(
            contrast_exp, contrast_name)
        print("CONTRASTIVE EXPLANATION (why not the next class):")
        for c in contrast_exp.conditions_to_alter:
            print(f"  - {c.condition_str} (observed: {c.observed_value:.2f})")
        print(f"  \"{contrast_text}\"")
        print("-" * 70)
    print("VERBALIZED NATURAL LANGUAGE EXPLANATION:")
    print(f"  \"{nl_text}\"")
    print("-" * 70)
    print(f"AUDIT VERDICT: {report.audit_summary}")
    print("=" * 70)

    if args.out:
        payload = {
            "image": args.image,
            "region_mode": args.regions,
            "patch_transform": transform.mode if transform is not None else None,
            "hierarchy": hierarchy,
            "decision_path": [s.condition_str for s in tree_head.get_decision_path(x)],
            "sufficient_conditions": [c.condition_str for c in suff_exp.conditions],
            "verification_status": suff_exp.certificate.status.value,
            "nl_explanation": nl_text,
            "audit_summary": report.audit_summary,
            "predicted_class": pred_species,
        }
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"--> Saved report to {args.out}")


if __name__ == "__main__":
    main()
