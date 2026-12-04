"""Execute the frozen 24-fit synthetic mechanism protocol on CPU."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from environment import (ACTIONS, EVAL_COSTS, HORIZON, TRAIN_COSTS, Z_VALUES, action_array,
                         choose_action, episodes, exact_teacher, mapped_actions, observation,
                         rollout_returns, state_grid, transitions)
from models import Model, clone, freeze_except, parameter_counts


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


def weights_hash(module):
    digest = hashlib.sha256()
    for key, value in module.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_support(costs):
    grid = state_grid(costs)
    advantages = []
    for c, t, z, q in zip(grid["cost"], grid["t"], grid["z"], grid["q"]):
        teacher = TEACHERS[float(c)][0]
        values = teacher[int(t), int(z), int(q) + 1]
        advantages.append(values.max() - values)
    return grid, tensor(grid["x"]), tensor(grid["context"]), tensor(np.array(advantages))


TEACHERS = {float(c): exact_teacher(c) for c in EVAL_COSTS}


def stage(model, mode, data, validation, support, seed, steps=400, pretrain=False):
    freeze_except(model, mode)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.002)
    rng = np.random.default_rng(seed)
    x_train, y_train = tensor(data["x"]), tensor(data["y"])
    x_val, y_val = tensor(validation["x"]), tensor(validation["y"])
    grid, sx, context, advantage = support
    logs = []
    best, best_weights, best_step = float("inf"), None, None
    started = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        if pretrain and step == 101 and model.representation.discrete:
            model.representation.initialize_codes(x_train[:4096], seed + 3)
        indices = rng.integers(0, len(x_train), 256)
        x, y = x_train[indices], y_train[indices]
        quantize = not (pretrain and step <= 100)
        output = model(x, quantize=quantize)
        prediction_loss = F.mse_loss(output["prediction"], y)
        reconstruction_loss = F.mse_loss(output["reconstruction"], x)
        if mode == "reconstruction":
            loss = reconstruction_loss + output["vq_loss"]
        elif mode == "prediction_head":
            loss = prediction_loss
        elif mode == "prediction_joint":
            loss = prediction_loss + 0.01 * reconstruction_loss + output["vq_loss"]
        else:
            si = rng.integers(0, len(sx), 256)
            decision = model(sx[si], context[si])
            distortion = (decision["logits"].softmax(-1) * advantage[si]).sum(-1).mean()
            loss = distortion
            if mode == "decision_joint":
                loss = loss + 0.1 * prediction_loss + 0.01 * reconstruction_loss + output["vq_loss"]
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        if step % 100 == 0:
            model.eval()
            with torch.no_grad():
                vout = model(x_val, quantize=quantize)
                val_mse = float(F.mse_loss(vout["prediction"], y_val))
                val_rec = float(F.mse_loss(vout["reconstruction"], x_val))
                doutput = model(sx, context, quantize=quantize)
                val_distortion = float((doutput["logits"].softmax(-1) * advantage).sum(-1).mean())
            criterion = val_rec if mode == "reconstruction" else (val_distortion if mode in ("decision_joint", "headonly") else val_mse)
            # Pretraining finishes its quantized stage: never select an unquantized AE state.
            if criterion < best and (not pretrain or step > 100):
                best, best_weights, best_step = criterion, copy.deepcopy(model.state_dict()), step
            logs.append({"step": step, "train_loss": float(loss.detach()), "validation_mse": val_mse,
                         "validation_reconstruction": val_rec, "validation_distortion": val_distortion,
                         "selection_criterion": criterion, "elapsed_seconds": time.perf_counter() - started})
    elapsed = time.perf_counter() - started
    model.load_state_dict(best_weights)
    return {"mode": mode, "steps_executed": steps, "selected_step": best_step, "selected_criterion": best,
            "seconds": elapsed, "parameters": parameter_counts(model), "curve": logs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("research/kdd2027/experiments/minimal_mechanism_20261019"))
    args = parser.parse_args()
    root = args.output
    protocol_path = root / "PROTOCOL.json"
    protocol = json.loads(protocol_path.read_text())
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if (root / "TRAINING_COMPLETE.json").exists():
        raise RuntimeError("Completed experiment exists; refuse accidental rerun/overwrite")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train = transitions(protocol["seeds"]["training_data"], 32768)
    validation = transitions(protocol["seeds"]["validation_data"], 8192)
    support = make_support(TRAIN_COSTS)
    write_json(root / "data_manifest.json", {name: {"seed": protocol["seeds"][key], "count": len(data["y"]),
                 "sha256": hashlib.sha256(data["x"].tobytes() + data["y"].tobytes()).hexdigest()}
                 for name, key, data in [("train", "training_data", train), ("validation", "validation_data", validation)]})
    total_start = time.perf_counter()
    completed = []
    shared_logs = []
    for model_seed in protocol["seeds"]["model"]:
        for discrete in (False, True):
            prefix = "vq" if discrete else "continuous"
            torch.manual_seed(model_seed)
            initialization_started = time.perf_counter()
            base = Model(discrete)
            initialization_seconds = time.perf_counter() - initialization_started
            initialized_hash = weights_hash(base)
            base_log = stage(base, "reconstruction", train, validation, support, model_seed + 1000, pretrain=True)
            shared = root / "shared" / f"{prefix}_seed{model_seed}"
            shared.mkdir(parents=True, exist_ok=True)
            torch.save(base.state_dict(), shared / "reconstruction.pt")
            reconstruction_hash = weights_hash(base)
            frozen = clone(base)
            frozen_log = stage(frozen, "prediction_head", train, validation, support, model_seed + 2000)
            predicted = clone(base)
            predicted_log = stage(predicted, "prediction_joint", train, validation, support, model_seed + 2000)
            torch.save(predicted.state_dict(), shared / "prediction_stage.pt")
            write_json(shared / "stages.json", {"initialization_seconds": initialization_seconds,
                       "initialized_hash": initialized_hash, "reconstruction_checkpoint_hash": reconstruction_hash,
                       "pretraining": base_log, "frozen_prediction": frozen_log, "joint_prediction": predicted_log})
            shared_logs.append({"representation": prefix, "model_seed": model_seed,
                                "seconds": base_log["seconds"] + frozen_log["seconds"] + predicted_log["seconds"]})
            for condition, starting, mode in [("recon", frozen, "prediction_head"), ("pred", predicted, "prediction_joint"),
                                              ("decision", predicted, "decision_joint"), ("headonly", predicted, "headonly")]:
                model = clone(starting)
                before = weights_hash(model.representation)
                predictor_before = weights_hash(model.predictor)
                starting_hash = weights_hash(model)
                policy_before = weights_hash(model.policy)
                log = stage(model, mode, train, validation, support, model_seed + 3000)
                method = f"{prefix}_{condition}"
                directory = root / "fits" / f"{method}_seed{model_seed}"
                directory.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "method": method, "model_seed": model_seed,
                            "protocol_sha256": protocol_hash}, directory / "checkpoint.pt")
                metadata = {"method": method, "model_seed": model_seed, "protocol_sha256": protocol_hash,
                            "final_stage": log, "shared_pretraining": str(shared), "independent_equivalent_steps": 1200,
                            "starting_checkpoint_hash": starting_hash, "policy_before_hash": policy_before,
                            "representation_before_hash": before, "representation_after_hash": weights_hash(model.representation),
                            "predictor_before_hash": predictor_before, "predictor_after_hash": weights_hash(model.predictor),
                            "headonly_freeze_verified": condition != "headonly" or (before == weights_hash(model.representation) and predictor_before == weights_hash(model.predictor))}
                if not metadata["headonly_freeze_verified"]:
                    raise RuntimeError("Frozen representation changed")
                write_json(directory / "training.json", metadata)
                completed.append({"method": method, "model_seed": model_seed, "seconds": log["seconds"]})
                print(f"finished {method} seed={model_seed} steps=400", flush=True)
    # This marker is written before opening test labels or any test trajectory.
    write_json(root / "TRAINING_COMPLETE.json", {"protocol_sha256": protocol_hash, "fits": completed,
                "shared_stages": shared_logs, "total_training_wall_seconds": time.perf_counter() - total_start,
                "test_was_used_for_training": False, "torch": torch.__version__, "numpy": np.__version__})
    export_evaluation(root, protocol)


def export_evaluation(root, protocol):
    grid = state_grid(EVAL_COSTS)
    x, context = tensor(grid["x"]), tensor(grid["context"])
    mapping_states, mapping_nuisance = episodes(protocol["seeds"]["mapping_validation"], 4096)
    test = transitions(protocol["seeds"]["test_prediction"], 8192)
    all_rows = []
    diagnostic_rows = []
    for directory in sorted((root / "fits").iterdir()):
        checkpoint = torch.load(directory / "checkpoint.pt", weights_only=False)
        method, seed = checkpoint["method"], checkpoint["model_seed"]
        model = Model(method.startswith("vq_"))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        started = time.perf_counter()
        with torch.no_grad():
            output = model(x, context)
        seconds = time.perf_counter() - started
        prediction = output["prediction"].numpy()
        probabilities = output["logits"].softmax(-1).numpy()
        alpha = None
        selection_scores = []
        if method.endswith("_recon") or method.endswith("_pred"):
            for candidate in (0, .5, 1, 2, 4):
                indices = mapped_actions(prediction, grid, candidate)
                tables = action_array(grid, indices)
                score = np.mean([rollout_returns(tables[EVAL_COSTS.index(c)], c, mapping_states, mapping_nuisance).mean() for c in TRAIN_COSTS])
                selection_scores.append({"alpha": candidate, "mean_utility_training_costs": float(score)})
            alpha = max(selection_scores, key=lambda r: r["mean_utility_training_costs"])["alpha"]
            indices = mapped_actions(prediction, grid, alpha)
            probabilities = np.eye(3)[indices]
        else:
            indices = choose_action(probabilities)
        write_json(directory / "mapping_selection.json", {"alpha": alpha, "independent_seed": protocol["seeds"]["mapping_validation"],
                     "costs_used": list(TRAIN_COSTS), "scores": selection_scores, "policy_evaluation": "deterministic"})
        rows = []
        for i in range(len(prediction)):
            rows.append({"method": method, "model_seed": seed, "cost": float(grid["cost"][i]), "t": int(grid["t"][i]),
                         "z": int(grid["z"][i]), "nuisance": int(grid["nuisance"][i]), "q": int(grid["q"][i]),
                         "prediction": float(prediction[i]), "action": int(ACTIONS[indices[i]]),
                         "prob_minus": float(probabilities[i, 0]), "prob_zero": float(probabilities[i, 1]), "prob_plus": float(probabilities[i, 2])})
        with (directory / "actions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        all_rows.extend(rows)
        with torch.no_grad():
            test_output = model(tensor(test["x"]))
            test_prediction = test_output["prediction"].numpy()
        codes = output["codes"].numpy()
        code_counts = np.bincount(codes[codes >= 0], minlength=4) if method.startswith("vq_") else np.zeros(4)
        proportions = code_counts / max(code_counts.sum(), 1)
        positive = proportions[proportions > 0]
        metadata = {"method": method, "model_seed": seed, "test_prediction_mse": float(np.mean((test_prediction - test["y"]) ** 2)),
                    "test_conditional_mean_mse": float(np.mean((test_prediction - 0.8 * Z_VALUES[test["z"]]) ** 2)),
                    "active_codes_uniform_support": int(np.sum(code_counts > 0)), "effective_codes_uniform_support": float(np.exp(-np.sum(positive * np.log(positive)))) if len(positive) else None,
                    "code_counts_uniform_support": code_counts.tolist(), "action_table_inference_seconds": seconds,
                    "inference_scope": "full encoder, quantization, prediction and policy heads on 3456 states; excludes file output", "mapping_alpha": alpha}
        write_json(directory / "diagnostics.json", metadata)
        diagnostic_rows.append(metadata)
    with (root / "action_tables.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
    np.savez_compressed(root / "teacher_reference.npz", costs=np.array(EVAL_COSTS),
                        q=np.stack([TEACHERS[c][0] for c in EVAL_COSTS]), values=np.stack([TEACHERS[c][1] for c in EVAL_COSTS]))
    write_json(root / "diagnostics.json", diagnostic_rows)
    write_json(root / "EXPORT_COMPLETE.json", {"fits": len(diagnostic_rows), "rows": len(all_rows),
                "action_table_sha256": hashlib.sha256((root / "action_tables.csv").read_bytes()).hexdigest(),
                "test_prediction_seed": protocol["seeds"]["test_prediction"], "models_frozen_before_test": True})
    print(f"exported {len(diagnostic_rows)} frozen models and {len(all_rows)} state actions", flush=True)


if __name__ == "__main__":
    main()
