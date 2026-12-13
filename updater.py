import logging
import os
import stat
import tempfile
import threading
import time
import zipfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests

logger = logging.getLogger("relay")

REPOSITORY = os.getenv("GITHUB_REPOSITORY", "kokofixcomputers/1minrelay-v4")
BRANCH = os.getenv("GITHUB_BRANCH", "main")
TOKEN = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
try:
    UPDATE_INTERVAL = max(60, int(os.getenv("GITHUB_UPDATE_INTERVAL", "300")))
except ValueError:
    UPDATE_INTERVAL = 300


def _headers():
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {TOKEN}",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _latest_commit():
    branch = quote(BRANCH, safe="")
    response = requests.get(
        f"https://api.github.com/repos/{REPOSITORY}/commits/{branch}",
        headers=_headers(),
        timeout=30,
    )
    response.raise_for_status()
    sha = response.json().get("sha")
    if not sha:
        raise ValueError("GitHub did not return a commit SHA")
    return sha


def _sync_archive():
    branch = quote(BRANCH, safe="")
    response = requests.get(
        f"https://api.github.com/repos/{REPOSITORY}/zipball/{branch}",
        headers=_headers(),
        timeout=120,
    )
    response.raise_for_status()

    root = Path(__file__).resolve().parent
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if member.is_dir() or len(path.parts) < 2 or ".." in path.parts:
                continue
            relative_path = Path(*path.parts[1:])
            if relative_path.parts and relative_path.parts[0] == ".git":
                continue

            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                continue

            target = (root / relative_path).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                    temporary.write(archive.read(member))
                os.replace(temporary_path, target)
                if mode:
                    target.chmod(mode & 0o777)
            finally:
                if temporary_path is not None and temporary_path.exists():
                    temporary_path.unlink()


def _update_loop():
    last_sha = None
    while True:
        try:
            latest_sha = _latest_commit()
            if latest_sha != last_sha:
                _sync_archive()
                last_sha = latest_sha
                logger.info("Updated application files from %s (%s)", REPOSITORY, latest_sha[:7])
        except Exception as exc:
            logger.warning("GitHub auto-update failed: %s", exc)
        time.sleep(UPDATE_INTERVAL)


def start_updater():
    if not TOKEN:
        logger.warning("GitHub auto-update disabled; set GITHUB_TOKEN to enable it.")
        return

    threading.Thread(target=_update_loop, name="github-auto-updater", daemon=True).start()
