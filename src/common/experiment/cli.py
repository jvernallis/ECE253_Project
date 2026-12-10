"""Command line shared by experiments 01-04 (`main_for`)."""
from __future__ import annotations

import argparse

from src.common.config import load_config, resolve_path
from src.common.seeding import seed_everything

from .items import output_subdir
from .runner import evaluate, log, merge_shards, tune


def main_for(default_config: str, argv: list[str] | None = None, doc: str = "") -> int:
    """Parse the experiment command line, then tune and/or evaluate (or merge shards)."""
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--config", default=default_config)
    ap.add_argument("--mode", choices=["tune", "eval", "all"], default="eval")
    ap.add_argument("--source", choices=["imagenet", "own", "raw"], default=None, help="override data.source")
    ap.add_argument("--out", default=None, help="override output_dir")
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="use only the first N scenes per class in each split (a sample run); "
                         "outputs go to <output_dir>_mpcN unless --out is given")
    ap.add_argument("--tune-max-scenes", type=int, default=None,
                    help="tune on only N validation scenes, spread evenly over the classes")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="run only these method labels (`none` is always kept)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--shard", default=None, metavar="I/N",
                   help="eval only scenes I, I+N, ... of the test set into per_image.shardIofN.csv "
                        "(needs chosen_params.json from --mode tune)")
    g.add_argument("--merge-shards", type=int, default=None, metavar="N",
                   help="merge N shard CSVs into per_image.csv, summary.csv and plots")
    args = ap.parse_args(argv)
    shard = None
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            ap.error("--shard I/N needs 0 <= I < N")
        if args.mode != "eval":
            ap.error("--shard only works with --mode eval")
        shard = (i, n)
    cfg = load_config(args.config)
    if args.methods:
        keep = set(args.methods) | {"none"}
        unknown = keep - {m["label"] for m in cfg["methods"]}
        if unknown:
            ap.error(f"unknown methods: {sorted(unknown)}")
        cfg["methods"] = [m for m in cfg["methods"] if m["label"] in keep]
        cfg["tune"] = {k: v for k, v in (cfg.get("tune") or {}).items() if k in keep}
    if args.tune_max_scenes:
        cfg["tune_max_scenes"] = args.tune_max_scenes
    if args.source:
        cfg["data"]["source"] = args.source
    base_out = args.out or cfg["output_dir"]
    if args.max_per_class:
        cfg["data"]["max_per_class"] = args.max_per_class
        if not args.out:
            base_out = f"{base_out}_mpc{args.max_per_class}"
    seed_everything(cfg["seed"])
    tag = cfg["data"]["source"]
    out_dir = resolve_path(base_out) / output_subdir(tag)
    if args.merge_shards:
        merge_shards(cfg, out_dir, args.merge_shards)
        log.info("outputs in %s", out_dir)
        return 0
    if args.mode in ("tune", "all"):
        tune(cfg, out_dir)
    if args.mode in ("eval", "all"):
        evaluate(cfg, out_dir, shard)
    log.info("outputs in %s", out_dir)
    return 0
