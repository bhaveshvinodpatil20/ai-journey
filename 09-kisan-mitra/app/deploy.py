"""Put the Space together in build/space, check it, and upload it.

    python app/deploy.py            # only build and check
    python app/deploy.py --upload   # and send it to Hugging Face, creating the Space if needed

It needs the official pages (`python -m src.engine.schemes`) and the intent classifier
(`python -m src.engine.intents`). **Only the public sections go in**, and the check stops the upload
if any text of another source is found in any file.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.engine import schemes  # noqa: E402
from src.engine.intents import MODEL as INTENTS  # noqa: E402

SPACE = "rajpatil1390/kisan-mitra"
BUILD = PROJECT / "build" / "space"
SECRET = re.compile(r"hf_[A-Za-z0-9]{20,}|\b\d{8,10}:[A-Za-z0-9_-]{35}\b")


def build() -> None:
    from safetensors.numpy import save_file

    from src.engine.search import Embedder

    shutil.rmtree(BUILD, ignore_errors=True)
    skip = shutil.ignore_patterns("__pycache__", "evaluate.py", "samples.py")
    shutil.copytree(PROJECT / "src", BUILD / "src", ignore=skip)
    shutil.copytree(PROJECT.parent / "src" / "common", BUILD / "common", ignore=skip)
    for name in ("app.py", "README.md", "requirements.txt"):
        shutil.copy(PROJECT / "app" / name, BUILD / name)
    # The classifier looks for its weights here, as in the repo.
    shutil.copytree(INTENTS, BUILD / "outputs" / INTENTS.name)
    chunks = schemes.load("public")
    (BUILD / "index").mkdir()
    schemes.save(chunks, BUILD / "index" / "chunks.jsonl")
    vectors = Embedder("cpu").encode([schemes.passage(chunk) for chunk in chunks], "passage")
    save_file({"vectors": vectors}, BUILD / "index" / "vectors.safetensors")


def problems(folder: Path, everything: list[dict]) -> list[str]:
    """Why this folder must not be published. Empty if it may."""
    found = []
    allowed = {chunk["id"] for chunk in schemes.publishable(everything)}
    texts = {
        path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8", errors="ignore")
        for path in folder.rglob("*")
        if path.is_file()
    }
    for line in texts.get("index/chunks.jsonl", "").splitlines():
        chunk = json.loads(line)
        pointer = chunk.get("withheld") and not chunk["text"] and not chunk["hindi"]
        if chunk["id"] not in allowed and not pointer:
            found.append(f"index/chunks.jsonl has {chunk['id']}")
    for name, text in texts.items():
        if SECRET.search(text) or Path(name).name.startswith(".env"):
            found.append(f"{name} looks like it holds a secret")
        for chunk in everything:
            if chunk["id"] not in allowed:
                if chunk["text"][:80] in text or chunk["hindi"] in text:
                    found.append(f"{name} has text of {chunk['id']}")
    return found


def upload() -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.repo_exists(SPACE, repo_type="space"):
        # Ask for ZeroGPU now: a free account may not have a Gradio Space on a CPU.
        api.create_repo(SPACE, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g")
        print("created the Space", SPACE)
    commit = api.upload_folder(
        repo_id=SPACE,
        repo_type="space",
        folder_path=BUILD,
        delete_patterns="*",
        commit_message="Deploy ai-journey 09-kisan-mitra",
    )
    print("uploaded", commit.oid[:8], f"to https://huggingface.co/spaces/{SPACE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    build()
    if found := problems(BUILD, schemes.load("private")):
        sys.exit("NOT uploaded:\n" + "\n".join(found))
    public = sum(not chunk.get("withheld") for chunk in schemes.load("public"))
    print(f"{BUILD} is ready: {public} public sections, no other text")
    if args.upload:
        upload()


if __name__ == "__main__":
    main()
