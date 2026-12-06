"""Local Vietnamese Gradio interface for the four ViT classifiers."""

import argparse
from pathlib import Path

from ..config import DEFAULT_OUTPUT
from .app import create_app


# Doc cong, thiet bi va thu muc mo hinh roi khoi chay giao dien Gradio.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    create_app(args.output, args.device).queue().launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False,
    )
