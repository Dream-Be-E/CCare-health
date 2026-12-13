"""Keep UI regressions isolated from the account database and one another."""

from copy import deepcopy

import pytest


@pytest.fixture(autouse=True)
def isolated_app_account_store(request, monkeypatch):
    # AppTest executes app.py, including its authenticated startup hooks. All
    # unrelated UI tests use a fresh, in-memory account database for each test.
    if not hasattr(request.module, "AppTest"):
        yield
        return

    import streamlit as st

    from backend.health_record_store import HealthState, HealthStoreConflict

    rows = {}

    class FakeHealthRecordStore:
        def __init__(self, **_kwargs):
            pass

        def load(self, *, email):
            state, revision = rows.get(email, ({}, 0))
            return HealthState(state=deepcopy(state), revision=revision)

        def save(self, *, email, state, expected_revision):
            revision = rows.get(email, ({}, 0))[1]
            if revision != expected_revision:
                raise HealthStoreConflict(revision)
            rows[email] = (deepcopy(state), revision + 1)
            return revision + 1

    monkeypatch.setattr("backend.health_record_store.SupabaseHealthRecordStore", FakeHealthRecordStore)
    st.cache_resource.clear()
    try:
        yield
    finally:
        st.cache_resource.clear()
