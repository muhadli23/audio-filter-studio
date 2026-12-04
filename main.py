"""Entry point for Non-Ideal Audio Filter Studio."""

from __future__ import annotations

import argparse
from pathlib import Path

from app import AudioFilterStudioApp


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Non-Ideal Audio Filter Studio — Interactive LPF/HPF/BPF/BSF Music Filter"
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional audio file (.wav, .mp3, .flac, .ogg) to open on launch.",
    )
    args = parser.parse_args()

    app = AudioFilterStudioApp(initial_file=args.file)
    app.mainloop()


if __name__ == "__main__":
    main()
