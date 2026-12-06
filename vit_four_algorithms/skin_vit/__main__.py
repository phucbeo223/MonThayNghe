"""One entry point: python -m skin_vit <command> [options]."""

import argparse
import importlib
import sys

COMMANDS = {
    "train": (".training.cli", "Train the four classifiers"),
    "web": (".ui.cli", "Start the local Gradio interface"),
    "compare": (".evaluation.compare", "Compare original and balanced runs"),
    "evaluate": (".evaluation.balanced", "Re-evaluate saved classifiers"),
    "confusion": (".evaluation.confusion", "Export confusion matrix figures"),
    "finetune": (".experiments.cli", "Fine-tune the full ViT on balanced data"),
    "cache": (".data.balanced_cache", "Prepare verified balanced feature caches"),
    "restore": (".data.restore", "Restore and verify balanced image copies"),
}


# Doc lenh nguoi dung nhap va goi main() cua module tuong ung.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, help=description, add_help=False)
    args, remaining = parser.parse_known_args(argv)
    previous_argv = sys.argv
    try:
        sys.argv = [f"python -m skin_vit {args.command}", *remaining]
        module = importlib.import_module(COMMANDS[args.command][0], package="skin_vit")
        module.main()
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
