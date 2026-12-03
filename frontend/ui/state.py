from __future__ import annotations

from typing import Any
import uuid

import streamlit as st

from core import api_client
from core.api_client import ApiError

ALL_DOCS = "__all__"  # scope value meaning "every document in the subject"
_UNSET = object()


def _defaults() -> dict:
    return {
        "user": None,
        "subject": None,
        "docs_panel": None,       # None = automatic (open while the subject has no documents)
        "show_new_subject": False,
        "show_delete_subject": False,
        "chat_id": None,          # None until the first /ask creates the chat
        "chat_doc_id": None,
        "scope_doc": ALL_DOCS,    # scope of an existing chat (None = all documents)
        "chat_subject": None,     # subject the chat state belongs to
        "chat_messages": [],
        "uploader_version": 0,
        "chat_view_id": uuid.uuid4().hex,
        "editing_last": False,
        "stream_job": None,
        "prefs_loaded": False,
        "preferred_model": None,
        "_saved_prefs": {},
    }


def init_state() -> None:
    for key, value in _defaults().items():
        if key not in st.session_state:
            st.session_state[key] = value


def new_view() -> None:
    """Mark the chat screen as a different conversation (see StreamJob.view_id)."""
    st.session_state["chat_view_id"] = uuid.uuid4().hex
    st.session_state["editing_last"] = False


def reset_chat() -> None:
    """Back to a blank 'new chat' screen."""
    new_view()
    st.session_state["chat_id"] = None
    st.session_state["chat_doc_id"] = None
    st.session_state["chat_messages"] = []
    st.session_state["scope_doc"] = ALL_DOCS


def reset_all() -> None:
    """Log out: wipe everything for this browser session and forget the saved login."""
    st.session_state.clear()
    init_state()
    st.session_state["_restore_attempted"] = True
    st.session_state["_session_clear"] = True


def docs_panel_open(subject_docs: list) -> bool:
    """Is the right-hand documents panel showing? Open by default until there is a document."""
    choice = st.session_state.get("docs_panel")
    return (not subject_docs) if choice is None else bool(choice)


def record_saved_preferences(
    *,
    preferred_model: Any = _UNSET,
    last_subject: Any = _UNSET,
    last_chat_id: Any = _UNSET,
) -> None:
    """Update the local cache of what is already stored in MongoDB (no network call)."""
    saved = dict(st.session_state.get("_saved_prefs") or {})
    if preferred_model is not _UNSET:
        saved["preferred_model"] = preferred_model
        st.session_state["preferred_model"] = preferred_model
    if last_subject is not _UNSET:
        saved["last_subject"] = last_subject
    if last_chat_id is not _UNSET:
        saved["last_chat_id"] = last_chat_id
    st.session_state["_saved_prefs"] = saved


def save_preferences(
    *,
    preferred_model: Any = _UNSET,
    last_subject: Any = _UNSET,
    last_chat_id: Any = _UNSET,
) -> None:
    """Persist changed preference fields to MongoDB without disrupting UI interactions."""
    if not st.session_state.get("user"):
        return

    saved = dict(st.session_state.get("_saved_prefs") or {})
    kwargs: dict[str, Any] = {}

    if preferred_model is not _UNSET and saved.get("preferred_model") != preferred_model:
        kwargs["preferred_model"] = preferred_model
        st.session_state["preferred_model"] = preferred_model
    if last_subject is not _UNSET and saved.get("last_subject") != last_subject:
        kwargs["last_subject"] = last_subject
    if last_chat_id is not _UNSET and saved.get("last_chat_id") != last_chat_id:
        kwargs["last_chat_id"] = last_chat_id

    if not kwargs:
        return

    try:
        api_client.update_preferences(**kwargs)
        saved.update(kwargs)
        st.session_state["_saved_prefs"] = saved
    except ApiError:
        pass  # non-blocking: never break navigation if a preference write hiccups