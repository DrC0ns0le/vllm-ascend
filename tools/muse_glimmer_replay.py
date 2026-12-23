# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Prepare isolated Glimmer CPU fixtures and compare all ranks against frozen traces."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "examples/muse_glimmer/reference.zip"
DIGEST = "be9da5307c3c650409e170eeeafc12675812a1f814ac32fe303f840ec0adfb7d"
CASES = ("rebase", "resized")
MODES = ("bf_repo_exact", "bf_repo_exact_limited", "bf_repo_exact_boundary")
PROMPTS = ("text", "image", "video", "imagevideo")
FIELDS = (
    "mode",
    "phase",
    "prompt",
    "hit",
    "computed",
    "output",
    "plain",
    "reference",
    "plain_target_kv_max",
    "metrics",
    "trace",
)


def prepare(archive: zipfile.ZipFile, dest: Path) -> None:
    """Restore shared tokenizer assets without seeding a candidate run with saved outputs."""
    dest.mkdir(parents=True, exist_ok=False)
    for name in archive.namelist():
        if "/bf_repo_exact" in name or name.startswith(("rebase/target-", "rebase/draft-")):
            continue
        archive.extract(name, dest)
    for folder in ("sim/hf", "rebase/tp/hf", "resized/tp/hf", "muse/tokenizers/glimmer_1_5"):
        path = dest / folder
        path.mkdir(parents=True)
        for name in (
            "config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ):
            shutil.copyfile(dest / "target" / name, path / name)
    print(f"Prepared {dest.resolve()}. Run the simulations from the checkout root.")


def compare(archive: zipfile.ZipFile, dest: Path, case: str, mode: str) -> None:
    """Demand the recorded token path and numerical diagnostics, allowing collective counts to change."""
    for rank in range(4):
        name = f"{case}/tp/{mode}-{rank}.json"
        expected = json.loads(archive.read(name))
        actual = json.loads((dest / name).read_bytes())
        if actual["rank"] != rank or len(actual["results"]) != 8:
            raise ValueError(f"{name}: incomplete or wrong rank")
        for baseline, result in zip(expected["results"], actual["results"], strict=True):
            for field in FIELDS:
                if result[field] != baseline[field]:
                    label = f"{name} {baseline['mode']} {baseline['phase']} {field}"
                    if field == "trace":
                        for i, step in enumerate(result[field]):
                            if i >= len(baseline[field]) or step != baseline[field][i]:
                                raise ValueError(f"{label}: first changed verification step {i}")
                    raise ValueError(f"{label}: expected {baseline[field]}, got {result[field]}")
    print(f"{case}/{mode}: all four ranks match the frozen CPU reference")


def verify(archive: zipfile.ZipFile, case: str, mode: str) -> None:
    """Validate saved fixtures without unpacking or importing PyTorch."""
    reference = None
    for rank in range(4):
        name = f"{case}/tp/{mode}-{rank}.json"
        data = json.loads(archive.read(name))
        rows = data["results"]
        if data["rank"] != rank or len(rows) != 8 or (reference is not None and rows != reference):
            raise ValueError(f"{name}: missing or inconsistent rank data")
        reference = rows
    tokens = proposals = accepted = 0
    for i, row in enumerate(rows):
        metrics = row["metrics"]
        checked = 15 * len(row["trace"])
        if not (
            row["mode"] == PROMPTS[i // 2]
            and row["phase"] == ("cold", "warm")[i % 2]
            and row["hit"] == ((4, 20, 32, 52)[i // 2] if i % 2 else 0)
            and row["output"] == row["plain"] == row["reference"] == rows[i ^ 1]["output"]
            and row["trace"] == rows[i ^ 1]["trace"]
            and row["plain_target_kv_max"] == 0
            and all(value == 0 for key, value in metrics.items() if key.endswith("_err"))
            and metrics["draft_matches"] == metrics["draft_checked"] == checked
        ):
            raise ValueError(f"{case}/{mode}: failed saved row {i}")
        tokens += len(row["output"])
        proposals += checked
        accepted += metrics["accepted"]
    print(
        f"{case}/{mode}: {tokens} output tokens, {proposals} proposals, {accepted} accepted (boundary uses injection)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check archived data only")
    commands.add_parser("prepare", help="extract into a new directory").add_argument("dest", type=Path)
    check = commands.add_parser("compare", help="compare fresh TP4 runs")
    check.add_argument("dest", type=Path)
    check.add_argument("--case", choices=CASES)
    check.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        parser.error("reference.zip differs from the pinned archive")
    with zipfile.ZipFile(ARCHIVE) as archive:
        if args.command == "prepare":
            prepare(archive, args.dest)
            return
        for case in CASES:
            for mode in MODES:
                if args.command == "verify":
                    verify(archive, case, mode)
                elif args.case in (None, case) and args.mode in (None, mode):
                    compare(archive, args.dest, case, mode)


if __name__ == "__main__":
    main()
