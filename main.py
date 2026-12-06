"""Entry point for Non-Ideal Audio Filter Studio (Web UI default + optional Tkinter mode)."""

from __future__ import annotations

import argparse
from pathlib import Path
import webbrowser

from web_server import create_server, find_free_port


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
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Localhost port for the Web UI server (default: auto starting at 8765).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the local Web UI server without auto-opening a browser tab.",
    )
    parser.add_argument(
        "--legacy-tk",
        action="store_true",
        help="Launch the legacy Tkinter desktop window instead of the Web UI.",
    )
    args = parser.parse_args()

    if args.legacy_tk:
        from app import AudioFilterStudioApp

        app = AudioFilterStudioApp(initial_file=args.file)
        app.mainloop()
        return

    port = args.port if args.port > 0 else find_free_port(8765)
    server, _state = create_server(host="127.0.0.1", port=port, initial_file=args.file)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"Non-Ideal Audio Filter Studio running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Audio Filter Studio...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
