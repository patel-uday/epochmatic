"""Execute notebooks in a fresh kernel; never reuse hidden interactive state."""

import sys
from pathlib import Path


def main():
    import nbformat
    from nbclient import NotebookClient

    path = Path(sys.argv[1])
    notebook = nbformat.read(path, as_version=4)
    try:
        NotebookClient(
            notebook,
            timeout=None,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent.resolve())}},
        ).execute()
    finally:
        import os

        output = Path(os.environ.get("EM_OUTPUT_DIR", "."))
        output.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, output / "executed.ipynb")


if __name__ == "__main__":
    main()
