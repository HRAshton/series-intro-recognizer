"""Plan a stable release from reachable version tags and conventional commits."""

import os
import re
import subprocess
from pathlib import Path

TAG = re.compile(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
HEADER = re.compile(r"^([a-z]+)(?:\([^\n()]+\))?(!)?: .+")
BREAKING = re.compile(r"^BREAKING[ -]CHANGE: .+", re.MULTILINE)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def version_tuple(tag: str) -> tuple[int, int, int]:
    match = TAG.fullmatch(tag)
    if match is None:
        raise ValueError(f"Invalid stable version tag: {tag}")
    return int(match[1]), int(match[2]), int(match[3])


def release_level(messages: list[str]) -> str | None:
    level = None
    for message in messages:
        header = HEADER.match(message.split("\n", 1)[0])
        if header is None:
            continue
        if header[2] or BREAKING.search(message):
            return "major"
        if header[1] == "feat":
            level = "minor"
        elif header[1] in {"fix", "perf"} and level is None:
            level = "patch"
    return level


def next_tag(tag: str, level: str) -> str:
    major, minor, patch = version_tuple(tag)
    if level == "major":
        return f"v{major + 1}.0.0"
    if level == "minor":
        return f"v{major}.{minor + 1}.0"
    if level == "patch":
        return f"v{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unknown release level: {level}")


def plan(retry_tag: str = "") -> tuple[str, str, bool]:
    head = git("rev-parse", "HEAD")
    tags = git("tag", "--merged", "HEAD").splitlines()
    if retry_tag:
        version_tuple(retry_tag)
        if retry_tag not in tags:
            raise ValueError("Retry tag must exist and be reachable from master")
        return retry_tag, git("rev-parse", f"refs/tags/{retry_tag}^{{commit}}"), True

    stable_tags = [tag for tag in tags if TAG.fullmatch(tag)]
    if not stable_tags:
        raise ValueError("No reachable stable version tag to use as a baseline")
    baseline = max(stable_tags, key=version_tuple)
    messages = git("log", "--format=%B%x00", f"{baseline}..HEAD").split("\0")
    level = release_level([message.strip() for message in messages if message.strip()])
    if level is None:
        return "", head, False
    tag = next_tag(baseline, level)
    if git("tag", "--list", tag):
        raise ValueError(f"Tag already exists outside the release history: {tag}")
    return tag, head, False


if __name__ == "__main__":
    tag, sha, retry = plan(os.environ.get("RETRY_TAG", "").strip())
    print(f"Release tag: {tag or '(none)'}; commit: {sha}; retry: {retry}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.write(f"tag={tag}\nsha={sha}\nretry={str(retry).lower()}\n")
