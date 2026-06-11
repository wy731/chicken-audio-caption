"""from aac_metrics import evaluate
from inference import EnClap
from tqdm import tqdm
import os
import pandas as pd 
import argparse
import torch 
import csv

# You may change metrics to evaluate
metric_list = ["meteor", "spider"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", "-c", type=str, required=True)
    parser.add_argument("--clap_ckpt", '-cl', type=str, required=True)
    parser.add_argument('--test_csv', '-ts', required=True, type=str)
    parser.add_argument('--from_preprocessed', '-fp', action="store_true")
    parser.add_argument('--audio_path', '-ap', type=str, required=False)
    parser.add_argument('--encodec_path', '-ep', type=str, required=False)
    parser.add_argument('--clap_path', '-cp', type=str, required=False)
    parser.add_argument('--save_path', '-s', type=str, required=False)
    parser.add_argument('--num_captions', '-n', type=int, default=5)
    args = parser.parse_args()

    enclap = EnClap(
        ckpt_path=args.ckpt, 
        clap_ckpt_path=args.clap_ckpt, 
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    df = pd.read_csv(args.test_csv)

    print(f"> Making Predictions for model {args.ckpt}...")
    predictions = []
    references = []
    for idx in tqdm(range(len(df)), dynamic_ncols=True, colour="BLUE"):
        if args.from_preprocessed:
            wav_path = df.loc[idx]['file_path']
            encodec_path = os.path.join(args.encodec_path, wav_path)
            clap_path = os.path.join(args.clap_path, wav_path)
            prediction = enclap.infer_from_encodec(encodec_path, clap_path)[0]
        else:
            wav_path = df.loc[idx]['file_path'].replace(".npy", ".wav")
            wav_path = os.path.join(args.audio_path, wav_path)
            prediction = enclap.infer_from_audio_file(wav_path)[0]

        predictions.append(prediction)
        reference = []
        for i in range(1, args.num_captions+1):
            reference.append(df.loc[idx][f'caption_{i}'])        
        references.append(reference)

    print("> Evaluating predictions...")
    result = evaluate(predictions, references, metrics=metric_list)
    result = {k: round(v.item(),4) for k, v in result[0].items()}
    print(result)

    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
        with open(args.save_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_path', 'prediction'])
            for idx in tqdm(range(len(df))):
                writer.writerow([df.loc[idx]['file_path'], predictions[idx]])

        print("> Saved prediction at ", args.save_path)"""
# evaluate.py
# ============================================================
# Official COCO-caption based evaluation for Audio Captioning
# Metrics:
# BLEU-1/2/3/4, METEOR, ROUGE_L, CIDEr, SPICE, SPIDEr
# ============================================================
import json
import random
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
import re

from coco_caption.pycocotools.coco import COCO
from coco_caption.pycocoevalcap.eval import COCOEvalCap


# ============================================================
# Template-normalization rules (tune as needed)
# ============================================================

_LEAD_PATTERNS = [
    r"from an auditory perspective\s*,\s*",
    r"from an acoustic perspective\s*,\s*",
    r"acoustically\s*,\s*",
    r"auditorily\s*,\s*",
    r"from a listening perspective\s*,\s*",
    r"from a perceptual perspective\s*,\s*",
]

_SUBJECT_PATTERNS = [
    r"\bthis call\b",
    r"\bthe call\b",
    r"\bthis sound\b",
    r"\bthe sound\b",
    r"\bthis vocalization\b",
    r"\bthe vocalization\b",
    r"\bthis cry\b",
    r"\bthe cry\b",
    r"\bthis voice\b",
    r"\bthe voice\b",
]

_ENDING_PATTERNS = [
    (r"\bterminates quickly\b", "ends quickly"),
    (r"\bstops shortly afterwards\b", "ends quickly"),
    (r"\bfades out rapidly\b", "ends quickly"),
    (r"\bends immediately\b", "ends quickly"),
    (r"\bends abruptly\b", "ends quickly"),
    (r"\bfollowed by a rapid cessation\b", "ends quickly"),
    (r"\bwith a rapid cessation\b", "ends quickly"),
    (r"\band then ends quickly\b", "ends quickly"),
    (r"\band ends quickly\b", "ends quickly"),
    (r"\bthen ends quickly\b", "ends quickly"),
]

_DURATION_PATTERNS = [
    (r"\blasts for a very short time\b", "is very short"),
    (r"\bhas a brief vocal duration\b", "is very short"),
    (r"\bis emitted only briefly\b", "is very short"),
    (r"\bis produced over a short span\b", "is very short"),
    (r"\bhas a relatively short duration\b", "is very short"),
    (r"\bfor a short time\b", "is very short"),
    (r"\bover a short time\b", "is very short"),
    (r"\bover a short span\b", "is very short"),
]

_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def normalize_caption(
    s: str,
    drop_leading: bool = True,
    drop_subject: bool = True,
    unify_duration: bool = False,
    unify_ending: bool = False,
    drop_skeleton: bool = True,   # ✅ 新增：直接删除骨架
    to_lower: bool = True,
) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    if s == "":
        return ""

    if to_lower:
        s = s.lower()

    if drop_leading:
        for p in _LEAD_PATTERNS:
            s = re.sub(p, "", s)

    if drop_subject:
        for p in _SUBJECT_PATTERNS:
            s = re.sub(p, "", s)

    # ✅ 把“短时长/快速结束”这类高频骨架直接删掉（不要替换成统一短语）
    if drop_skeleton:
        for p, _ in _DURATION_PATTERNS:
            s = re.sub(p, "", s)
        for p, _ in _ENDING_PATTERNS:
            s = re.sub(p, "", s)

        # 顺便把一些你数据里常见的骨架连接词也干掉（可按需扩展）
        s = re.sub(r"\b(is|was|are|be|being|been)\b", " ", s)
        s = re.sub(r"\b(with|and|before|after|followed by|showing|exhibiting|presents|presenting)\b", " ", s)

    # 如果你仍想保留归一化（可选）
    if unify_duration:
        for p, rep in _DURATION_PATTERNS:
            s = re.sub(p, rep, s)
    if unify_ending:
        for p, rep in _ENDING_PATTERNS:
            s = re.sub(p, rep, s)

    s = _PUNCT_RE.sub(" ", s)
    s = " ".join(s.split())
    return s


def _dedup_keep_order(items: List[str]) -> List[str]:
    """Deduplicate a list while keeping order."""
    seen = set()
    out = []
    for x in items:
        x = "" if x is None else str(x)
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ============================================================
# COCO format helpers
# ============================================================

def _reformat_to_coco(predictions: List[str], references: List[List[str]]):
    """Convert predictions & references into MSCOCO format."""
    assert len(predictions) == len(references)

    pred = []
    ref = {
        "info": {"description": "Audio Captioning Evaluation"},
        "licenses": [],
        "type": "captions",
        "audio samples": [],
        "annotations": [],
    }

    ann_id = 0
    for audio_id, (p, refs) in enumerate(zip(predictions, references)):
        pred.append({"audio_id": audio_id, "caption": p})
        ref["audio samples"].append({"id": audio_id})

        for r in refs:
            ref["annotations"].append(
                {"audio_id": audio_id, "id": ann_id, "caption": r}
            )
            ann_id += 1

    return pred, ref


# ============================================================
# Core evaluation
# ============================================================

def evaluate(
    predictions: List[str],
    references: List[List[str]],
    metrics: Optional[List[str]] = None,   # kept for compatibility
    normalize: bool = False,
    dedup_references: bool = True,
    keep_tmp: bool = False,
    debug_dump: bool = False,
    debug_dump_path: str = "tmp_eval/debug_normalize_samples.txt",
) -> Dict[str, float]:
    """
    COCO-caption evaluation wrapper.

    Args:
        predictions: list[str]
        references: list[list[str]]
        normalize: whether to normalize template-like phrasing before scoring
        dedup_references: whether to deduplicate refs per sample (recommended)
        keep_tmp: keep temp json files (for debugging)
        debug_dump: dump a few samples of (orig -> normalized) into a txt file

    Returns:
        dict[str, float]
    """
    assert len(predictions) == len(references)

    # ensure refs are list[list[str]]
    references = [r if isinstance(r, (list, tuple)) else [r] for r in references]

    # per-sample ref dedup (before normalize)
    if dedup_references:
        references = [_dedup_keep_order(refs) for refs in references]

    # normalize (optional)
    if normalize:
        preds_norm = [normalize_caption(p) for p in predictions]
        refs_norm = [[normalize_caption(r) for r in refs] for refs in references]

        # normalize may create duplicates again
        if dedup_references:
            refs_norm = [_dedup_keep_order(refs) for refs in refs_norm]

        # optionally dump some samples for inspection
        if debug_dump:
            Path(debug_dump_path).parent.mkdir(parents=True, exist_ok=True)
            with open(debug_dump_path, "w", encoding="utf-8") as f:
                n_show = min(30, len(predictions))
                for i in range(n_show):
                    f.write(f"[{i}] ORIG_PRED: {predictions[i]}\n")
                    f.write(f"[{i}] NORM_PRED: {preds_norm[i]}\n")
                    f.write("ORIG_REFS:\n")
                    for rr in references[i]:
                        f.write(f"  - {rr}\n")
                    f.write("NORM_REFS:\n")
                    for rr in refs_norm[i]:
                        f.write(f"  - {rr}\n")
                    f.write("\n" + "-" * 80 + "\n\n")

        predictions = preds_norm
        references = refs_norm

    # build COCO json
    pred_json, ref_json = _reformat_to_coco(predictions, references)

    tmp_dir = Path("tmp_eval")
    tmp_dir.mkdir(exist_ok=True)

    uid = f"{random.randint(0, 10**9)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    pred_file = tmp_dir / f"{uid}_pred.json"
    ref_file = tmp_dir / f"{uid}_ref.json"

    with pred_file.open("w", encoding="utf-8") as f:
        json.dump(pred_json, f, ensure_ascii=False)

    with ref_file.open("w", encoding="utf-8") as f:
        json.dump(ref_json, f, ensure_ascii=False)

    # run COCO evaluation
    coco = COCO(str(ref_file))
    coco_res = coco.loadRes(str(pred_file))

    coco_eval = COCOEvalCap(coco, coco_res)
    coco_eval.params["audio_id"] = coco_res.getAudioIds()
    coco_eval.evaluate()

    coco_scores = coco_eval.eval

    results = {
        "bleu_1": float(coco_scores["Bleu_1"]),
        "bleu_2": float(coco_scores["Bleu_2"]),
        "bleu_3": float(coco_scores["Bleu_3"]),
        "bleu_4": float(coco_scores["Bleu_4"]),
        "meteor": float(coco_scores["METEOR"]),
        "rouge_l": float(coco_scores["ROUGE_L"]),
        "cider": float(coco_scores["CIDEr"]),
        "spice": float(coco_scores["SPICE"]),
        "spider": float((coco_scores["CIDEr"] + coco_scores["SPICE"]) / 2.0),
    }

    # cleanup
    if not keep_tmp:
        try:
            pred_file.unlink()
            ref_file.unlink()
        except Exception:
            pass

    return results
