import fnmatch
import json
import os
import random
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

# --- CONFIGURATION ---
ROOT_DIR = Path("data/repos")  # Directory to scan / clone into
REPOS_LIST_FILE = Path("data/repos.json")
OUTPUT_FILE = Path("data/fim_dataset.jsonl")
SAMPLES_PER_FILE = 5  # Multiplier: How many samples to generate per source file
# Use the same tokenizer as fine_tune.py's model to avoid cutting tokens
TOKENIZER_NAME = "Qwen/Qwen2.5-Coder-3B"
MIN_WINDOW_TOKENS = 20
MAX_WINDOW_TOKENS = 200  # keep within training max length
MIN_TARGET_TOKENS = 1
MAX_TARGET_TOKENS = 20

# File extensions to include (add your preferred languages)
ALLOWED_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".rs",
    ".go",
    ".lua",
    ".c",
    ".cpp",
    ".h",
    ".java",
    ".sh",
}

# Directories to strictly ignore
IGNORE_DIRS = {
    ".git",
    "node_modules",
    "target",
    "dist",
    "build",
    "venv",
    "__pycache__",
    ".vscode",
    ".idea",
    "vendor",
}

# Qwen/StarCoder FIM Tokens
FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
EOS_TOKEN = "<|endoftext|>"
_TOKENIZER = None


class GitignoreMatcher:
    """Lightweight .gitignore matcher (subset of git rules)."""

    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.patterns = []
        gitignore_path = repo_root / ".gitignore"
        if gitignore_path.is_file():
            with gitignore_path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    self.patterns.append(line)

    def matches(self, path: Path, is_dir: bool = False) -> bool:
        rel = os.path.relpath(path, self.repo_root)
        rel = rel.replace(os.sep, "/")
        basename = path.name

        for pattern in self.patterns:
            pat = pattern.rstrip("/")
            dir_only = pattern.endswith("/")

            if dir_only and not is_dir:
                continue

            # Anchored pattern (starts with /) applies from repo root
            if pattern.startswith("/"):
                target = rel
                if fnmatch.fnmatch(target, pat.lstrip("/")):
                    return True
                continue

            # Unanchored pattern can match anywhere or just the basename
            if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(basename, pat):
                return True

        return False


def load_repo_urls():
    with REPOS_LIST_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{REPOS_LIST_FILE} must contain a JSON list of repo URLs.")
    return data


def clone_repos(urls):
    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    for url in urls:
        repo_name = url.rstrip("/").split("/")[-1]
        if repo_name.endswith(".git"):
            repo_name = repo_name[:-4]
        repo_path = ROOT_DIR / repo_name
        if repo_path.exists():
            print(f"[skip] {url} already cloned at {repo_path}")
            continue

        print(f"[clone] {url} -> {repo_path}")
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(repo_path)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as e:
            print(f"[error] Failed to clone {url}: {e.stderr.decode().strip()}")


def is_valid_file(filename):
    """Checks if file has a valid extension and isn't a hidden file."""
    if filename.startswith("."):
        return False
    _, ext = os.path.splitext(filename)
    return ext in ALLOWED_EXTENSIONS


def get_tokenizer():
    """Lazy-load the tokenizer so we don't reinitialize per file."""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    return _TOKENIZER


def create_fim_samples(content, file_path):
    """Generates variable-sized FIM samples from a single file content using token boundaries."""
    samples = []
    tokenizer = get_tokenizer()

    # Tokenize once to avoid cutting inside token boundaries
    tokens = tokenizer.encode(content, add_special_tokens=False)
    content_len = len(tokens)

    # Skip empty or extremely small files
    if content_len < MIN_WINDOW_TOKENS:
        return []

    for _ in range(SAMPLES_PER_FILE):
        # 1. DYNAMIC CONTEXT SIZE (token-based)
        window_size = random.randint(
            MIN_WINDOW_TOKENS, min(MAX_WINDOW_TOKENS, content_len)
        )

        # 2. Select a random window from the file
        if content_len <= window_size:
            start_idx = 0
            end_idx = content_len
        else:
            start_idx = random.randint(0, content_len - window_size)
            end_idx = start_idx + window_size

        window_tokens = tokens[start_idx:end_idx]

        # 3. Pick a random split point (Cursor Position) within that window
        if len(window_tokens) < MIN_TARGET_TOKENS + 2:
            continue
        split_point = random.randint(1, len(window_tokens) - 1)

        prefix_tokens = window_tokens[:split_point]
        suffix_tokens = window_tokens[split_point:]

        if len(suffix_tokens) < MIN_TARGET_TOKENS:
            continue

        # Target length in tokens
        target_len = random.randint(
            MIN_TARGET_TOKENS, min(MAX_TARGET_TOKENS, len(suffix_tokens))
        )
        target_tokens = suffix_tokens[:target_len]
        new_suffix_tokens = suffix_tokens[target_len:]

        prefix = tokenizer.decode(prefix_tokens, skip_special_tokens=True)
        target = tokenizer.decode(target_tokens, skip_special_tokens=True)
        new_suffix = tokenizer.decode(new_suffix_tokens, skip_special_tokens=True)

        # 4. Construct the formatted string
        # In a real FIM training scenario, the 'target' is implicitly the code
        # that naturally follows, but for formatting we need to identify the
        # "missing middle".
        #
        # STRATEGY: We simulate a user pausing. We take a chunk from the
        # start of the suffix to be the "Middle" (Target) that the model must predict.
        # Format: <PRE> ...prefix... <SUF> ...new_suffix... <MID> ...target... <EOS>
        formatted_text = f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{new_suffix}{FIM_MIDDLE}{target}{EOS_TOKEN}"

        samples.append(
            {
                "text": formatted_text,
                "metadata": {"source": file_path, "window_size": len(window_tokens)},
            }
        )

    return samples


def main():
    total_samples = 0

    repo_urls = load_repo_urls()
    clone_repos(repo_urls)

    print(f"Scanning {ROOT_DIR} for source code...")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as outfile:
        for repo_dir in ROOT_DIR.iterdir():
            if not repo_dir.is_dir():
                continue

            matcher = GitignoreMatcher(repo_dir)

            for root, dirs, files in os.walk(repo_dir):
                # Skip ignored directories (global + repo .gitignore)
                dirs[:] = [
                    d
                    for d in dirs
                    if d not in IGNORE_DIRS
                    and not matcher.matches(Path(root) / d, is_dir=True)
                ]

                for file in files:
                    if not is_valid_file(file):
                        continue

                    file_path = Path(root) / file
                    if matcher.matches(file_path):
                        continue

                    try:
                        with file_path.open(
                            "r", encoding="utf-8", errors="ignore"
                        ) as f:
                            content = f.read()

                        # Generate samples
                        new_samples = create_fim_samples(content, str(file_path))

                        # Write to JSONL immediately
                        for sample in new_samples:
                            json.dump(sample, outfile)
                            outfile.write("\n")
                            total_samples += 1

                    except Exception as e:
                        print(f"Skipping {file_path}: {e}")

    print("--- Done! ---")
    print(f"Generated {total_samples} samples.")
    print(f"Dataset saved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
