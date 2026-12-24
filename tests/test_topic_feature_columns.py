"""The per-topic feature columns (m036): schema, storage and form parsing."""

import sqlite3
from pathlib import Path

import pytest

from app import crud
from app.database import get_connection, init_db
from app.models import MUTE_TERM_MAX_CHARS, MUTE_TERMS_MAX, SEARCH_QUERY_MAX_CHARS, NotifyFrequency, Topic
from app.web.routers._validation import (
    parse_mute_terms,
    parse_notify_frequency,
    parse_notify_rules,
    parse_search_query,
)

_NEW_COLUMNS = {"mute_terms", "search_query", "notify_frequency", "notify_rules", "feed_token"}


def _topic_columns(conn: sqlite3.Connection) -> set[str]:
    return {row[1] for row in conn.execute("PRAGMA table_info(topics)").fetchall()}


def _schema(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name").fetchall()
    return [(row[0], row[1]) for row in rows]


class TestMigration036:
    def test_fresh_database_has_columns_and_index(self, db_conn: sqlite3.Connection) -> None:
        assert _topic_columns(db_conn) >= _NEW_COLUMNS
        indexes = {row[0] for row in db_conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert "idx_topics_feed_token" in indexes

    def test_rerun_is_a_noop(self, db_conn: sqlite3.Connection) -> None:
        from app.migrations.m036_topic_feature_columns import up

        before = _schema(db_conn)
        up(db_conn)
        up(db_conn)
        assert _schema(db_conn) == before

    def test_registered(self) -> None:
        from app.migrations import MIGRATIONS

        versions = [m[0] for m in MIGRATIONS]
        assert versions == sorted(versions)
        assert 36 in versions

    def test_upgrade_keeps_rows_and_matches_a_fresh_schema(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A database that predates m036 gains the columns with today's behaviour as defaults."""
        import app.migrations as migrations_mod

        real = list(migrations_mod.MIGRATIONS)
        old_path = tmp_path / "old.db"
        monkeypatch.setattr(migrations_mod, "MIGRATIONS", [m for m in real if m[0] < 36])
        init_db(old_path)
        conn = get_connection(old_path)
        try:
            assert not (_NEW_COLUMNS & _topic_columns(conn))
            conn.execute(
                "INSERT INTO topics (name, description, feed_urls, created_at) VALUES (?, ?, ?, ?)",
                ("Old", "desc", "[]", "2026-01-01T00:00:00+00:00"),
            )
            conn.commit()
        finally:
            conn.close()

        monkeypatch.setattr(migrations_mod, "MIGRATIONS", real)
        init_db(old_path)
        fresh_path = tmp_path / "fresh.db"
        init_db(fresh_path)

        upgraded, fresh = get_connection(old_path), get_connection(fresh_path)
        try:
            topic = crud.get_topic_by_name(upgraded, "Old")
            assert topic is not None
            assert topic.mute_terms == []
            assert topic.search_query is None
            assert topic.notify_frequency is NotifyFrequency.INSTANT
            assert topic.notify_rules == {}
            assert topic.feed_token is None
            assert _topic_columns(upgraded) == _topic_columns(fresh)
            index_sql = "SELECT sql FROM sqlite_master WHERE name = 'idx_topics_feed_token'"
            assert upgraded.execute(index_sql).fetchone()[0] == fresh.execute(index_sql).fetchone()[0]
        finally:
            upgraded.close()
            fresh.close()


class TestStorage:
    def _create(self, conn: sqlite3.Connection, **fields: object) -> Topic:
        topic = crud.create_topic(conn, Topic(name="T", description="d", **fields))  # type: ignore[arg-type]
        conn.commit()
        return topic

    def test_create_round_trips_every_field(self, db_conn: sqlite3.Connection) -> None:
        created = self._create(
            db_conn,
            mute_terms=["rumor", "leak"],
            search_query='"elden ring" dlc',
            notify_frequency=NotifyFrequency.WEEKLY,
            notify_rules={"phone": 4},
        )
        assert created.id is not None
        loaded = crud.get_topic(db_conn, created.id)
        assert loaded is not None
        assert loaded.mute_terms == ["rumor", "leak"]
        assert loaded.search_query == '"elden ring" dlc'
        assert loaded.notify_frequency is NotifyFrequency.WEEKLY
        assert loaded.notify_rules == {"phone": 4}

    @pytest.mark.parametrize("writer", [crud.update_topic, crud.update_topic_config])
    def test_update_writes_every_field(self, db_conn: sqlite3.Connection, writer) -> None:
        topic = self._create(db_conn)
        assert topic.id is not None
        topic.mute_terms = ["rumor"]
        topic.search_query = "query"
        topic.notify_frequency = NotifyFrequency.DAILY
        topic.notify_rules = {"mail": 2}
        writer(db_conn, topic)
        db_conn.commit()

        loaded = crud.get_topic(db_conn, topic.id)
        assert loaded is not None
        assert loaded.mute_terms == ["rumor"]
        assert loaded.search_query == "query"
        assert loaded.notify_frequency is NotifyFrequency.DAILY
        assert loaded.notify_rules == {"mail": 2}

    def test_feed_token_set_lookup_rotate_revoke(self, db_conn: sqlite3.Connection) -> None:
        topic = self._create(db_conn)
        assert topic.id is not None
        assert crud.set_topic_feed_token(db_conn, topic.id, "tok-1")
        found = crud.get_topic_by_feed_token(db_conn, "tok-1")
        assert found is not None and found.id == topic.id
        assert found.feed_token == "tok-1"

        assert crud.set_topic_feed_token(db_conn, topic.id, "tok-2")
        assert crud.get_topic_by_feed_token(db_conn, "tok-1") is None
        assert crud.get_topic_by_feed_token(db_conn, "tok-2") is not None

        assert crud.set_topic_feed_token(db_conn, topic.id, None)
        assert crud.get_topic_by_feed_token(db_conn, "tok-2") is None
        assert crud.get_topic_by_feed_token(db_conn, "") is None
        assert not crud.set_topic_feed_token(db_conn, 9999, "tok-3")

    def test_feed_token_is_unique_but_null_repeats(self, db_conn: sqlite3.Connection) -> None:
        first = self._create(db_conn)
        second = crud.create_topic(db_conn, Topic(name="U", description="d"))
        third = crud.create_topic(db_conn, Topic(name="V", description="d"))
        db_conn.commit()
        assert first.id is not None and second.id is not None and third.id is not None
        crud.set_topic_feed_token(db_conn, first.id, "same")
        with pytest.raises(sqlite3.IntegrityError):
            crud.set_topic_feed_token(db_conn, second.id, "same")
        # second and third both stay NULL: the partial index ignores them.
        assert crud.get_topic(db_conn, third.id) is not None

    def test_an_edit_cannot_revoke_the_feed_token(self, db_conn: sqlite3.Connection) -> None:
        topic = self._create(db_conn)
        assert topic.id is not None
        crud.set_topic_feed_token(db_conn, topic.id, "keep")
        stale = Topic(id=topic.id, name="T", description="edited")
        crud.update_topic_config(db_conn, stale)
        crud.update_topic(db_conn, stale)
        db_conn.commit()
        assert crud.get_topic_by_feed_token(db_conn, "keep") is not None

    def test_feed_token_never_leaves_through_a_dump(self, db_conn: sqlite3.Connection) -> None:
        topic = self._create(db_conn)
        assert topic.id is not None
        crud.set_topic_feed_token(db_conn, topic.id, "secret")
        loaded = crud.get_topic(db_conn, topic.id)
        assert loaded is not None and loaded.feed_token == "secret"
        assert "feed_token" not in loaded.model_dump()
        assert "secret" not in loaded.model_dump_json()


class TestParsers:
    def test_mute_terms_collapse_dedupe_and_keep_order(self) -> None:
        errors: list[str] = []
        assert parse_mute_terms("  Rumor \n\nleak   report\nRUMOR\n", errors) == ["Rumor", "leak report"]
        assert errors == []

    def test_mute_terms_blank_is_empty(self) -> None:
        errors: list[str] = []
        assert parse_mute_terms("  \n ", errors) == []
        assert errors == []

    def test_mute_terms_too_many(self) -> None:
        errors: list[str] = []
        value = "\n".join(f"term{i}" for i in range(MUTE_TERMS_MAX + 1))
        assert parse_mute_terms(value, errors) == []
        assert len(errors) == 1

    def test_mute_terms_too_long(self) -> None:
        errors: list[str] = []
        assert parse_mute_terms("x" * (MUTE_TERM_MAX_CHARS + 1), errors) == []
        assert len(errors) == 1

    def test_search_query(self) -> None:
        errors: list[str] = []
        assert parse_search_query("   ", errors) is None
        assert parse_search_query('  "elden ring"   dlc ', errors) == '"elden ring" dlc'
        assert errors == []
        assert parse_search_query("x" * (SEARCH_QUERY_MAX_CHARS + 1), errors) is None
        assert len(errors) == 1

    def test_notify_frequency(self) -> None:
        errors: list[str] = []
        assert parse_notify_frequency("", errors) is NotifyFrequency.INSTANT
        assert parse_notify_frequency("daily", errors) is NotifyFrequency.DAILY
        assert parse_notify_frequency(" weekly ", errors) is NotifyFrequency.WEEKLY
        assert errors == []
        assert parse_notify_frequency("hourly", errors) is NotifyFrequency.INSTANT
        assert len(errors) == 1

    def test_notify_rules(self) -> None:
        errors: list[str] = []
        assert parse_notify_rules("", errors) == {}
        assert parse_notify_rules("phone = 4\n\nmail=1\n", errors) == {"phone": 4, "mail": 1}
        assert errors == []

    @pytest.mark.parametrize("value", ["phone", "phone=", "phone=0", "phone=6", "phone=x", "Phone=3", "a b=3", "=3"])
    def test_notify_rules_reject_malformed(self, value: str) -> None:
        errors: list[str] = []
        assert parse_notify_rules(value, errors) == {}
        assert len(errors) == 1

    def test_notify_rules_reject_a_repeated_tag(self) -> None:
        errors: list[str] = []
        assert parse_notify_rules("phone=3\nphone=4", errors) == {}
        assert len(errors) == 1
