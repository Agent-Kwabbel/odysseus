"""Put this turn's attachments where the agent's shell and file tools can read them."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import shutil
import tempfile
import threading
from typing import Any, AsyncIterator, Iterator, Optional

from src.constants import AGENT_ISOLATED_TMP_DIRNAME, WORKSPACE_MOUNT

logger = logging.getLogger(__name__)

MAX_FILES = 20
MAX_TOTAL_BYTES = 256 * 1024 * 1024


def _safe_name(name: Any, taken: set) -> str:
    leaf = os.path.basename(str(name or "").replace("\\", "/"))
    leaf = "".join(ch for ch in leaf if ch.isprintable()).strip().lstrip(".")[-120:] or "file"
    candidate, number = leaf, 2
    while candidate.casefold() in taken:
        candidate, number = f"{number}-{leaf}", number + 1
    taken.add(candidate.casefold())
    return candidate


@contextlib.contextmanager
def staged_attachments(uploaded_files: Optional[list], workspace: Optional[str]) -> Iterator[list]:
    """Yield the owner-checked files under their /workspace paths; the copies last for one turn."""
    files = [
        item for item in (uploaded_files or [])[:MAX_FILES]
        if isinstance(item, dict) and item.get("path") and os.path.isfile(item["path"])
    ]
    folder, staged = None, []
    try:
        if files:
            from src.tool_execution import default_agent_workspace, vet_workspace
            root = vet_workspace(workspace) if workspace else default_agent_workspace()
            if root:
                scratch = os.path.join(root, AGENT_ISOLATED_TMP_DIRNAME)
                os.makedirs(scratch, exist_ok=True)
                # The agent can write here, so never follow a link it left behind.
                if not os.path.islink(scratch):
                    folder = tempfile.mkdtemp(prefix="attached-", dir=scratch)
        taken: set = set()
        total = 0
        for item in files if folder else ():
            total += os.path.getsize(item["path"])
            if total > MAX_TOTAL_BYTES:
                break
            name = _safe_name(item.get("name") or item.get("id"), taken)
            shutil.copyfile(item["path"], os.path.join(folder, name))
            inside = f"{AGENT_ISOLATED_TMP_DIRNAME}/{os.path.basename(folder)}/{name}"
            staged.append({**item, "path": f"{WORKSPACE_MOUNT}/{inside}"})
    except (OSError, RuntimeError):
        logger.warning("Could not place attachments in the workspace", exc_info=True)
    try:
        yield staged
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)


_SHELL_TOOLS = frozenset({"bash", "python"})
_chat_folders: dict = {}
_chat_folders_lock = threading.Lock()


def _chat_attachment_ids(uploaded_files: Any, history_session: Any) -> list:
    """Upload ids of this turn, then those of earlier messages, newest first."""
    found = [item.get("id") for item in uploaded_files or () if isinstance(item, dict)]
    for message in reversed(getattr(history_session, "history", None) or ()):
        metadata = message.get("metadata") if isinstance(message, dict) else getattr(message, "metadata", None)
        attachments = metadata.get("attachments") if isinstance(metadata, dict) else None
        found.extend(item.get("id") for item in attachments or () if isinstance(item, dict))
    return list(dict.fromkeys(item for item in found if isinstance(item, str) and item))[:MAX_FILES]


def _owned_files(ids: list, owner: str) -> list:
    from src.owner_identity import owns_record
    from src.tool_utils import get_upload_handler

    handler = get_upload_handler()
    files = []
    for upload_id in ids if handler is not None and owner else ():
        info = handler.resolve_upload(upload_id, owner=owner, allow_admin=False)
        if (isinstance(info, dict) and info.get("id") == upload_id and owns_record(owner, info.get("owner"))
                and info.get("path") and os.path.isfile(info["path"])):
            files.append(info)
    return files


def _stage_for_chat(ids: list, owner: str, session_id: str, workspace: Optional[str]) -> tuple:
    """Copy the files to paths that stay the same in every turn of the chat."""
    from src.tool_execution import default_agent_workspace, vet_workspace

    folder, staged = None, {}
    with _chat_folders_lock:
        try:
            files = _owned_files(ids, owner)
            root = (vet_workspace(workspace) if workspace else default_agent_workspace()) if files else None
            if not root:
                return None, {}
            scratch = os.path.join(root, AGENT_ISOLATED_TMP_DIRNAME)
            os.makedirs(scratch, exist_ok=True)
            if os.path.islink(scratch):
                return None, {}
            leaf = "chat-" + hashlib.sha256(f"{owner}\0{session_id}".encode()).hexdigest()[:16]
            target = os.path.join(scratch, leaf)
            if target not in _chat_folders:
                # Left by a stopped server, or put there by the agent.
                if os.path.islink(target) or os.path.isfile(target):
                    os.unlink(target)
                elif os.path.isdir(target):
                    shutil.rmtree(target)
                os.mkdir(target, 0o700)
            _chat_folders[target] = _chat_folders.get(target, 0) + 1
            folder = target
            total = 0
            for info in files:
                total += os.path.getsize(info["path"])
                if total > MAX_TOTAL_BYTES:
                    break
                part = hashlib.sha256(info["id"].encode()).hexdigest()[:8]
                name = _safe_name(info.get("name") or info.get("original_name") or info["id"], set())
                directory = os.path.join(folder, part)
                if not os.path.lexists(directory):
                    os.mkdir(directory, 0o700)
                    shutil.copyfile(info["path"], os.path.join(directory, name))
                staged[info["id"]] = f"{WORKSPACE_MOUNT}/{AGENT_ISOLATED_TMP_DIRNAME}/{leaf}/{part}/{name}"
        except (OSError, RuntimeError, ValueError):
            logger.warning("Could not place attachments in the workspace", exc_info=True)
    return folder, staged


def _release_chat_folder(folder: Optional[str]) -> None:
    if not folder:
        return
    with _chat_folders_lock:
        _chat_folders[folder] -= 1
        if _chat_folders[folder] <= 0:
            del _chat_folders[folder]
            shutil.rmtree(folder, ignore_errors=True)


@contextlib.asynccontextmanager
async def chat_attachments(options: dict) -> AsyncIterator[dict]:
    """Yield {upload id: /workspace path} for the chat's files while one turn runs.

    An approved command and a follow-up message run in a later turn than the one
    with the upload, so earlier files return to the same paths.
    """
    from src.owner_identity import acting_owner
    from src.tool_security import blocked_tools_for_owner

    owner, session_id = options.get("owner"), options.get("session_id")
    contract, policy = options.get("turn_contract"), options.get("tool_policy")
    approval = options.get("exact_approval")
    # Without a contract the engine picks the tools, and names the files only if a shell is among them.
    tools = set(_SHELL_TOOLS if contract is None else contract.offered)
    if approval is not None:
        tools.add(approval.pending.tool_name)
    tools = {
        tool for tool in tools & _SHELL_TOOLS - set(options.get("disabled_tools") or ())
        if policy is None or not policy.blocks(tool)
    }
    ids = _chat_attachment_ids(options.get("uploaded_files"), options.get("history_session"))
    if not (ids and session_id and tools - set(blocked_tools_for_owner(owner))):
        yield {}
        return
    work = asyncio.ensure_future(asyncio.to_thread(
        _stage_for_chat, ids, acting_owner(owner), str(session_id), options.get("workspace")))
    try:
        folder, staged = await asyncio.shield(work)
    except asyncio.CancelledError:
        work.add_done_callback(
            lambda done: None if done.cancelled() or done.exception() else _release_chat_folder(done.result()[0]))
        raise
    try:
        yield staged
    finally:
        _release_chat_folder(folder)
