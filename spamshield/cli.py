"""Command-line entry points for local dataset and model workflows."""
from __future__ import annotations

import argparse
import json

from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spamshield", description="Local SpamShield AI workflows")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help="safely extract and inventory configured data sources")
    sub.add_parser("prepare", help="normalize datasets and create leakage-aware splits")
    sub.add_parser("eda", help="prepare data and create EDA reports")
    tr = sub.add_parser("train", help="train local CPU baseline models")
    tr.add_argument("--profile", choices=["low-memory", "full"], default="low-memory")
    dl = sub.add_parser("train-dl", help="train the local TextCNN research model")
    dl.add_argument("--epochs", type=int, default=5)
    dl.add_argument("--profile", choices=["low-memory", "full"], default="low-memory")
    sub.add_parser("app", help="launch the Windows dashboard")
    args = parser.parse_args(argv)
    if args.command == "inventory":
        from .datasets import build_inventory
        rows = build_inventory()
        print(json.dumps({"files": len(rows), "report": "reports/dataset_inventory.csv"}, indent=2))
    elif args.command == "prepare":
        from .preprocess import prepare
        data = prepare()
        print(json.dumps({k: {"records": len(v), "labeled": int(v.label.notna().sum()) if "label" in v else 0} for k, v in data.items()}, indent=2))
    elif args.command == "eda":
        from .eda import generate
        result = generate()
        print(json.dumps({"datasets": {k: v["records"] for k, v in result["datasets"].items()}, "report": "reports/eda/index.html"}, indent=2))
    elif args.command == "train":
        from .training import train
        result = train(args.profile)
        for row in result:
            if row.get("selected"):
                print(f"{row['dataset']}: selected {row['model']}; test macro-F1={row['test']['macro_f1']:.4f}")
            else:
                print(f"{row.get('dataset')}/{row.get('model','')}: {row.get('status')} {row.get('error','')}")
    elif args.command == "train-dl":
        from .deep_learning import train_textcnn
        card = train_textcnn(args.epochs, args.profile)
        print(f"TextCNN test macro-F1={card['test']['macro_f1']:.4f}; artifact={card['artifact']}")
    elif args.command == "app":
        from .desktop_app import run
        run()


if __name__ == "__main__":
    main()
