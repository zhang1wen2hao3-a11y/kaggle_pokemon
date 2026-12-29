#!/usr/bin/env python3
"""Minimal behaviour-cloning smoke trainer for materialized CAT-PV slices.

The materialized NPZ files already contain padded token batches, action
positions, STOP positions, host count constraints, and all auxiliary targets.
This script turns them into teacher-forced (pick sequence + STOP) examples and
runs a small masked-loss BC loop.  It is intended for smoke tests on the
14-episode ``slice_v0``; a sharded/lazy loader should be used once the full
by_deck materialization is ready.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catpv import TokenBatch, CatPVModel, get_preset  # noqa: E402
from catpv.config import ALL_PREDICTION_HEADS  # noqa: E402

COUNT_HEADS = ("opp_hand_counts", "opp_deck_counts", "opp_prize_counts")
LABEL_WIDTH = 1432
MAX_PICKS = 64
from bcdataset.tokenizer import CONTENT_DIM  # noqa: E402


def _parse_heads(value: str) -> tuple[str, ...]:
    if not value or value == "all":
        return tuple(ALL_PREDICTION_HEADS)
    heads = tuple(x.strip() for x in value.split(",") if x.strip())
    unknown = set(heads) - set(ALL_PREDICTION_HEADS)
    if unknown:
        raise ValueError(f"unknown prediction heads: {sorted(unknown)}")
    return heads


class BCStore:
    """Load a materialized slice into padded dense arrays for a smoke test."""

    def __init__(self, data_dir: str, max_episodes: int = 0):
        files = sorted(Path(data_dir).glob("episode_*.npz"))
        if max_episodes:
            files = files[:max_episodes]
        if not files:
            raise FileNotFoundError(f"no episode_*.npz under {data_dir}")

        per_file = []
        episode_ids = []
        for path in files:
            with np.load(path) as z:
                n = int(z["value"].shape[0])
                length = int(z["mask"].shape[1])
                edges = int(z["edge_src"].shape[1])
                per_file.append((path, n, length, edges))
                episode_ids.append(int(path.stem.split("_")[-1]))
        total = sum(item[1] for item in per_file)
        max_len = max(item[2] for item in per_file)
        max_edges = max(item[3] for item in per_file)
        self.num_frames = total
        self.episode_ids = np.empty(total, dtype=np.int64)

        arrays: dict[str, np.ndarray] = {
            "content": np.zeros((total, max_len, CONTENT_DIM), dtype=np.float32),
            "token_type": np.zeros((total, max_len), dtype=np.int64),
            "role": np.zeros((total, max_len), dtype=np.int64),
            "mask": np.zeros((total, max_len), dtype=bool),
            "option_mask": np.zeros((total, max_len), dtype=bool),
            "edge_src": np.zeros((total, max_edges), dtype=np.int64),
            "edge_dst": np.zeros((total, max_edges), dtype=np.int64),
            "edge_type": np.zeros((total, max_edges), dtype=np.int64),
            "edge_mask": np.zeros((total, max_edges), dtype=bool),
            "min_count": np.zeros(total, dtype=np.int64),
            "max_count": np.zeros(total, dtype=np.int64),
            "action_positions": np.zeros((total, MAX_PICKS), dtype=np.int64),
            "action_length": np.zeros(total, dtype=np.int64),
            "stop_index": np.zeros(total, dtype=np.int64),
            "value": np.zeros(total, dtype=np.float32),
            "value_mask": np.zeros(total, dtype=bool),
            "match_value": np.zeros(total, dtype=np.float32),
            "match_value_mask": np.zeros(total, dtype=bool),
            "opp_hand_counts": np.zeros((total, LABEL_WIDTH), dtype=np.uint8),
            "opp_hand_mask": np.zeros(total, dtype=bool),
            "opp_deck_counts": np.zeros((total, LABEL_WIDTH), dtype=np.uint8),
            "opp_deck_mask": np.zeros(total, dtype=bool),
            "opp_prize_counts": np.zeros((total, LABEL_WIDTH), dtype=np.uint8),
            "opp_prize_mask": np.zeros(total, dtype=bool),
            "opp_next_action_type": np.zeros(total, dtype=np.int64),
            "opp_next_action_mask": np.zeros(total, dtype=bool),
            "threat": np.zeros(total, dtype=np.float32),
            "threat_mask": np.zeros(total, dtype=bool),
        }
        offset = 0
        for (path, n, length, edges), episode_id in zip(per_file, episode_ids):
            with np.load(path) as z:
                arrays["content"][offset : offset + n, :length, :] = z["content"]
                arrays["token_type"][offset : offset + n, :length] = z["token_type"]
                arrays["role"][offset : offset + n, :length] = z["role"]
                arrays["mask"][offset : offset + n, :length] = z["mask"]
                arrays["option_mask"][offset : offset + n, :length] = z["option_mask"]
                arrays["edge_src"][offset : offset + n, :edges] = z["edge_src"]
                arrays["edge_dst"][offset : offset + n, :edges] = z["edge_dst"]
                arrays["edge_type"][offset : offset + n, :edges] = z["edge_type"]
                arrays["edge_mask"][offset : offset + n, :edges] = z["edge_mask"]
                for key in (
                    "min_count",
                    "max_count",
                    "action_positions",
                    "action_length",
                    "stop_index",
                    "value",
                    "value_mask",
                    "match_value",
                    "match_value_mask",
                    "opp_hand_counts",
                    "opp_hand_mask",
                    "opp_deck_counts",
                    "opp_deck_mask",
                    "opp_prize_counts",
                    "opp_prize_mask",
                    "opp_next_action_type",
                    "opp_next_action_mask",
                    "threat",
                    "threat_mask",
                ):
                    arrays[key][offset : offset + n] = z[key]
            self.episode_ids[offset : offset + n] = episode_id
            offset += n
        self.arrays = arrays
        self.max_len = max_len
        self.max_edges = max_edges

        action_length = arrays["action_length"]
        max_k = int(action_length.max()) if total else 0
        prefix_indices = np.zeros((total, max_k), dtype=np.int64)
        prefix_mask = np.zeros((total, max_k), dtype=bool)
        targets = np.zeros((total, max_k + 1), dtype=np.int64)
        target_mask = np.zeros((total, max_k + 1), dtype=bool)
        for i in range(total):
            k = int(action_length[i])
            picks = arrays["action_positions"][i, :k]
            if k:
                prefix_indices[i, :k] = picks
                prefix_mask[i, :k] = True
                targets[i, :k] = picks
            targets[i, k] = int(arrays["stop_index"][i])
            target_mask[i, : k + 1] = True
        self.prefix_indices = prefix_indices
        self.prefix_mask = prefix_mask
        self.targets = targets
        self.target_mask = target_mask
        self.max_k = max_k
        print(
            f"loaded {len(files)} episodes / {total} frames; "
            f"max_len={max_len} max_edges={max_edges} max_picks={max_k}",
            flush=True,
        )


def _t(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(x).to(device)


def make_batch(
    store: BCStore, indices: np.ndarray, device: torch.device
) -> tuple[TokenBatch, dict[str, torch.Tensor]]:
    a = store.arrays
    batch = TokenBatch(
        content=_t(a["content"][indices], device),
        token_type=_t(a["token_type"][indices], device),
        role=_t(a["role"][indices], device),
        mask=_t(a["mask"][indices], device),
        option_mask=_t(a["option_mask"][indices], device),
        edge_src=_t(a["edge_src"][indices], device),
        edge_dst=_t(a["edge_dst"][indices], device),
        edge_type=_t(a["edge_type"][indices], device),
        edge_mask=_t(a["edge_mask"][indices], device),
        min_count=_t(a["min_count"][indices], device),
        max_count=_t(a["max_count"][indices], device),
    )
    labels = {
        "prefix_indices": _t(store.prefix_indices[indices], device),
        "prefix_mask": _t(store.prefix_mask[indices], device),
        "targets": _t(store.targets[indices], device),
        "target_mask": _t(store.target_mask[indices], device),
        "value": _t(a["value"][indices], device),
        "value_mask": _t(a["value_mask"][indices], device),
        "opp_hand_counts": _t(a["opp_hand_counts"][indices], device).float(),
        "opp_hand_mask": _t(a["opp_hand_mask"][indices], device),
        "opp_deck_counts": _t(a["opp_deck_counts"][indices], device).float(),
        "opp_deck_mask": _t(a["opp_deck_mask"][indices], device),
        "opp_prize_counts": _t(a["opp_prize_counts"][indices], device).float(),
        "opp_prize_mask": _t(a["opp_prize_mask"][indices], device),
        "opp_next_action_type": _t(a["opp_next_action_type"][indices], device),
        "opp_next_action_mask": _t(a["opp_next_action_mask"][indices], device),
        "threat": _t(a["threat"][indices], device),
        "threat_mask": _t(a["threat_mask"][indices], device),
    }
    return batch, labels


def _masked_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp_min(1)
    return (loss * mask).sum() / denom


def compute_losses(
    out: dict, labels: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    logits = out["logits"]
    targets = labels["targets"]
    target_mask = labels["target_mask"]
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1).clamp_min(0)
    flat_mask = target_mask.reshape(-1)
    policy_ce = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    policy_loss = _masked_mean(policy_ce, flat_mask)

    value_mask = labels["value_mask"]
    value_loss = _masked_mean((out["value"] - labels["value"]) ** 2, value_mask)

    parts: dict[str, torch.Tensor] = {
        "policy": policy_loss,
        "value": value_loss,
    }
    aux_terms: list[torch.Tensor] = []
    preds = out.get("preds") or {}
    for name in COUNT_HEADS:
        if name not in preds:
            continue
        pred = preds[name].clamp_min(1e-4)
        target = labels[name]
        mask = labels[f"{name[:-7]}_mask"] if name.endswith("_counts") else labels[name + "_mask"]
        # target * log(pred) is the sufficient statistic of the Poisson NLL;
        # the constant log(target!) term is omitted.
        term = (pred - target * torch.log(pred)).mean(dim=-1)
        loss = _masked_mean(term, mask)
        parts[name] = loss
        aux_terms.append(loss)
    if "opp_next_action_type" in preds:
        mask = labels["opp_next_action_mask"]
        logits_next = preds["opp_next_action_type"]
        target = labels["opp_next_action_type"].clamp_min(0)
        loss = _masked_mean(
            F.cross_entropy(logits_next, target, reduction="none"), mask
        )
        parts["opp_next_action_type"] = loss
        aux_terms.append(loss)
    if "threat" in preds:
        mask = labels["threat_mask"]
        loss = _masked_mean(
            F.binary_cross_entropy_with_logits(
                preds["threat"], labels["threat"], reduction="none"
            ),
            mask,
        )
        parts["threat"] = loss
        aux_terms.append(loss)
    aux_loss = torch.stack(aux_terms).sum() if aux_terms else policy_loss.new_zeros(())
    parts["aux"] = aux_loss
    return policy_loss, parts


@torch.no_grad()
def evaluate(
    model: CatPVModel,
    store: BCStore,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    value_weight: float,
    aux_weight: float,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    correct = 0
    target_count = 0
    next_correct = 0
    next_count = 0
    threat_correct = 0
    threat_count = 0
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        batch, labels = make_batch(store, batch_idx, device)
        out = model(
            batch,
            prefix_indices=labels["prefix_indices"],
            prefix_mask=labels["prefix_mask"],
        )
        policy_loss, parts = compute_losses(out, labels)
        total = (
            policy_loss
            + value_weight * parts["value"]
            + aux_weight * parts["aux"]
        )
        for key, val in parts.items():
            totals[key] = totals.get(key, 0.0) + float(val.item()) * len(batch_idx)
        totals["total"] = totals.get("total", 0.0) + float(total.item()) * len(batch_idx)
        count += len(batch_idx)

        pred = out["logits"].argmax(dim=-1)
        mask = labels["target_mask"]
        correct += int(((pred == labels["targets"]) & mask).sum().item())
        target_count += int(mask.sum().item())
        if "opp_next_action_type" in (out.get("preds") or {}):
            m = labels["opp_next_action_mask"]
            p = out["preds"]["opp_next_action_type"].argmax(dim=-1)
            next_correct += int(((p == labels["opp_next_action_type"]) & m).sum().item())
            next_count += int(m.sum().item())
        if "threat" in (out.get("preds") or {}):
            m = labels["threat_mask"]
            p = (torch.sigmoid(out["preds"]["threat"]) >= 0.5).float()
            threat_correct += int(((p == labels["threat"]) & m).sum().item())
            threat_count += int(m.sum().item())
    result = {k: v / max(1, count) for k, v in totals.items()}
    result["policy_token_acc"] = correct / max(1, target_count)
    result["next_action_acc"] = next_correct / max(1, next_count)
    result["threat_acc"] = threat_correct / max(1, threat_count)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/bc_materialize/slice_v0")
    ap.add_argument("--output-dir", default="runs/bc_slice_smoke")
    ap.add_argument("--preset", default="probe_4m")
    ap.add_argument("--injection", default="off")
    ap.add_argument("--heads", default="all")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--aux-weight", type=float, default=0.2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-episodes", type=int, default=2)
    ap.add_argument("--test-episodes", type=int, default=2)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"device={device}", flush=True)

    store = BCStore(args.data_dir, max_episodes=args.max_episodes)
    episodes = np.unique(store.episode_ids)
    rng = np.random.default_rng(args.seed)
    shuffled = rng.permutation(episodes)
    n_test = min(args.test_episodes, max(0, len(episodes) - 1))
    n_val = min(args.val_episodes, max(0, len(episodes) - 1 - n_test))
    test_eps = set(shuffled[:n_test].tolist())
    val_eps = set(shuffled[n_test : n_test + n_val].tolist())
    train_eps = set(shuffled[n_test + n_val :].tolist())
    train_idx = np.where(np.isin(store.episode_ids, list(train_eps)))[0]
    val_idx = np.where(np.isin(store.episode_ids, list(val_eps)))[0]
    test_idx = np.where(np.isin(store.episode_ids, list(test_eps)))[0]
    print(
        f"split train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
        f"episodes(train/val/test)={len(train_eps)}/{len(val_eps)}/{len(test_eps)}",
        flush=True,
    )

    cfg = get_preset(args.preset).replace(
        injection=args.injection,
        prediction_heads=_parse_heads(args.heads),
    )
    model = CatPVModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        running = 0.0
        running_parts: dict[str, float] = {}
        n_batches = 0
        for start in range(0, len(order), args.batch_size):
            if args.max_steps and step >= args.max_steps:
                break
            batch_idx = order[start : start + args.batch_size]
            batch, labels = make_batch(store, batch_idx, device)
            out = model(
                batch,
                prefix_indices=labels["prefix_indices"],
                prefix_mask=labels["prefix_mask"],
            )
            policy_loss, parts = compute_losses(out, labels)
            total = (
                policy_loss
                + args.value_weight * parts["value"]
                + args.aux_weight * parts["aux"]
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step += 1
            running += float(total.item())
            for key, value in parts.items():
                running_parts[key] = running_parts.get(key, 0.0) + float(value.item())
            n_batches += 1
            if step % 10 == 0:
                print(
                    f"epoch {epoch} step {step} total={total.item():.4f} "
                    f"policy={policy_loss.item():.4f} "
                    f"aux={parts['aux'].item():.4f}",
                    flush=True,
                )
            if args.max_steps and step >= args.max_steps:
                break
        train_loss = running / max(1, n_batches)
        train_parts = {
            key: value / max(1, n_batches) for key, value in running_parts.items()
        }
        val = (
            evaluate(
                model, store, val_idx, device, args.batch_size,
                args.value_weight, args.aux_weight,
            )
            if len(val_idx)
            else {}
        )
        row = {
            "epoch": epoch,
            "step": step,
            "train_total": train_loss,
            "train_parts": train_parts,
            "val": val,
        }
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"epoch {epoch} train_total={train_loss:.4f} "
            f"train_parts={train_parts} val={val}",
            flush=True,
        )
        if args.max_steps and step >= args.max_steps:
            break

    test = (
        evaluate(
            model, store, test_idx, device, args.batch_size,
            args.value_weight, args.aux_weight,
        )
        if len(test_idx)
        else {}
    )
    print(f"test={test}", flush=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "args": vars(args),
            "split": {
                "train_episodes": sorted(train_eps),
                "val_episodes": sorted(val_eps),
                "test_episodes": sorted(test_eps),
            },
        },
        out_dir / "checkpoint.pt",
    )
    (out_dir / "test_metrics.json").write_text(
        json.dumps(test, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved {out_dir / 'checkpoint.pt'}", flush=True)


if __name__ == "__main__":
    main()
