"""SQLite persistence layer for AdverCAP (matches ER & Class Diagrams)."""

from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import secrets
import sqlite3
from datetime import datetime, timezone
from typing import Any, Iterator

import config


class Database:
    """Manages SQLite schema, hashing, challenges, sites, and experiment logs."""

    DB: str = config.DB_PATH

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is not None:
            self.DB = db_path

    def db(self) -> sqlite3.Connection:
        """Open a SQLite connection with Row access and foreign keys enabled."""
        conn = sqlite3.connect(self.DB)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Context manager that commits/rolls back AND closes the SQLite connection."""
        with closing(self.db()) as conn:
            with conn:
                yield conn

    @staticmethod
    def sha(s: str) -> str:
        """Return SHA-256 hex digest of a string."""
        return hashlib.sha256(s.encode("utf-8")).hexdigest()

    def init_db(self, seed_demo: bool = True) -> None:
        """Create tables if missing and optionally seed the built-in demo site."""
        with self._tx() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sites (
                    site_key    TEXT PRIMARY KEY,
                    secret_hash TEXT NOT NULL,
                    name        TEXT NOT NULL,
                    domain      TEXT NOT NULL,
                    created     TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS challenges (
                    id          TEXT PRIMARY KEY,
                    answer_hash TEXT NOT NULL,
                    site_key    TEXT NOT NULL,
                    epsilon     REAL NOT NULL,
                    ocr_output  TEXT NOT NULL,
                    blinded     INTEGER NOT NULL,
                    expires     REAL NOT NULL,
                    FOREIGN KEY (site_key) REFERENCES sites(site_key) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    token       TEXT NOT NULL,
                    epsilon     REAL NOT NULL,
                    ocr_output  TEXT NOT NULL,
                    bot_blinded INTEGER NOT NULL,
                    human_ok    INTEGER NOT NULL,
                    site_key    TEXT NOT NULL,
                    ts          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (site_key) REFERENCES sites(site_key) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS users (
                    username      TEXT PRIMARY KEY,
                    email         TEXT DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role          TEXT NOT NULL CHECK (role IN ('customer', 'admin')),
                    created       TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS email_logs (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    recipient TEXT NOT NULL,
                    subject   TEXT NOT NULL,
                    body      TEXT NOT NULL,
                    status    TEXT NOT NULL,
                    error     TEXT DEFAULT '',
                    ts        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            # Safe migration if existing database.db had users table without email column
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "email" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN email TEXT DEFAULT ''")
            if seed_demo:
                existing = conn.execute(
                    "SELECT 1 FROM sites WHERE site_key = ?",
                    (config.DEMO_SITE_KEY,),
                ).fetchone()
                if not existing:
                    conn.execute(
                        """
                        INSERT INTO sites (site_key, secret_hash, name, domain, created)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            config.DEMO_SITE_KEY,
                            self.sha(config.DEMO_SECRET_KEY),
                            config.DEMO_SITE_NAME,
                            config.DEMO_SITE_DOMAIN,
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    )
                self._seed_default_users(conn)

    def _seed_default_users(self, conn: sqlite3.Connection) -> None:
        """Seed default customer and admin accounts if they do not already exist."""
        defaults = [
            (config.DEFAULT_CUSTOMER_USER, config.DEFAULT_CUSTOMER_EMAIL, config.DEFAULT_CUSTOMER_PASS, "customer"),
            (config.DEFAULT_ADMIN_USER, config.DEFAULT_ADMIN_EMAIL, config.DEFAULT_ADMIN_PASS, "admin"),
        ]
        now_iso = datetime.now(timezone.utc).isoformat()
        for username, email, password, role in defaults:
            row = conn.execute(
                "SELECT username, email FROM users WHERE username = ?",
                (username,),
            ).fetchone()
            if not row:
                conn.execute(
                    """
                    INSERT INTO users (username, email, password_hash, role, created)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (username, email, self.sha(password), role, now_iso),
                )
            elif not (row["email"] or "").strip():
                conn.execute(
                    "UPDATE users SET email = ? WHERE username = ?",
                    (email, username),
                )

    def create_customer(self, username: str, email: str, password: str) -> dict[str, str]:
        """Register a new customer portal account."""
        clean_user = username.strip()
        clean_email = email.strip().lower()
        created = datetime.now(timezone.utc).isoformat()

        with self._tx() as conn:
            dup_user = conn.execute(
                "SELECT 1 FROM users WHERE lower(username) = lower(?)",
                (clean_user,),
            ).fetchone()
            if dup_user:
                raise ValueError("Username is already taken.")

            dup_email = conn.execute(
                "SELECT 1 FROM users WHERE lower(email) = lower(?) AND email != ''",
                (clean_email,),
            ).fetchone()
            if dup_email:
                raise ValueError("An account with this email already exists.")

            conn.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created)
                VALUES (?, ?, ?, 'customer', ?)
                """,
                (clean_user, clean_email, self.sha(password), created),
            )

        return {
            "username": clean_user,
            "email": clean_email,
            "role": "customer",
            "created": created,
        }

    def authenticate_user(self, username: str, password: str) -> dict[str, str] | None:
        """Verify portal credentials (username or email) and return user info if valid."""
        clean_ident = (username or "").strip()
        if not clean_ident or not password:
            return None
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT username, email, password_hash, role
                FROM users
                WHERE lower(username) = lower(?) OR (email != '' AND lower(email) = lower(?))
                """,
                (clean_ident, clean_ident),
            ).fetchone()
        if not row or self.sha(password) != row["password_hash"]:
            return None
        return {
            "username": row["username"],
            "email": row["email"] or "",
            "role": row["role"],
        }

    def log_email(
        self,
        recipient: str,
        subject: str,
        body: str,
        status: str,
        error: str = "",
    ) -> None:
        """Persist outbound/simulated email records for audit and debugging."""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO email_logs (recipient, subject, body, status, error)
                VALUES (?, ?, ?, ?, ?)
                """,
                (recipient, subject, body, status, error),
            )

    def fetch_email_logs(self, limit: int = 25) -> list[dict[str, Any]]:
        """Retrieve recent email dispatch logs."""
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT id, recipient, subject, status, error, ts FROM email_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_live_snapshot(self, row_limit: int = 50) -> dict[str, Any]:
        """Return live schema, row counts, and sample rows for all SQLite tables."""
        import os

        table_order = ["sites", "challenges", "experiments", "users", "email_logs"]
        tables_data: list[dict[str, Any]] = []

        with self._tx() as conn:
            existing = {
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            ordered = [t for t in table_order if t in existing] + sorted(existing - set(table_order))

            for tbl in ordered:
                cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
                count = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                order_col = "id DESC" if "id" in cols else "rowid DESC"
                rows = conn.execute(
                    f"SELECT * FROM {tbl} ORDER BY {order_col} LIMIT ?",
                    (row_limit,),
                ).fetchall()
                tables_data.append(
                    {
                        "name": tbl,
                        "columns": cols,
                        "count": count,
                        "rows": [dict(r) for r in rows],
                    }
                )

        size_bytes = os.path.getsize(self.DB) if os.path.exists(self.DB) else 0
        return {
            "db_path": os.path.abspath(self.DB),
            "size_kb": round(size_bytes / 1024.0, 2),
            "tables": tables_data,
        }

    def register_site(self, name: str, domain: str) -> dict[str, str]:
        """Register a new customer website and return generated site_key and secret_key."""
        site_key = f"adver_site_{secrets.token_urlsafe(12)}"
        secret_key = f"adver_sec_{secrets.token_urlsafe(24)}"
        created = datetime.now(timezone.utc).isoformat()

        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO sites (site_key, secret_hash, name, domain, created)
                VALUES (?, ?, ?, ?, ?)
                """,
                (site_key, self.sha(secret_key), name.strip(), domain.strip(), created),
            )

        return {
            "site_key": site_key,
            "secret_key": secret_key,
            "name": name.strip(),
            "domain": domain.strip(),
            "created": created,
        }

    def get_site(self, site_key: str) -> dict[str, Any] | None:
        """Fetch a registered site record by site_key."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT site_key, secret_hash, name, domain, created FROM sites WHERE site_key = ?",
                (site_key,),
            ).fetchone()
        return dict(row) if row else None

    def list_sites(self) -> list[dict[str, Any]]:
        """Return all registered sites (excluding secret hashes)."""
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT site_key, name, domain, created FROM sites ORDER BY created DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_challenge(
        self,
        challenge_id: str,
        token: str,
        site_key: str,
        epsilon: float,
        ocr_output: str,
        blinded: int,
        expires: float,
    ) -> None:
        """Persist an issued challenge with a hashed answer."""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO challenges (id, answer_hash, site_key, epsilon, ocr_output, blinded, expires)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    challenge_id,
                    self.sha(token.upper()),
                    site_key,
                    float(epsilon),
                    ocr_output,
                    int(blinded),
                    float(expires),
                ),
            )

    def pop_challenge(self, challenge_id: str) -> dict[str, Any] | None:
        """Atomically retrieve and delete a challenge for one-time verification."""
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT id, answer_hash, site_key, epsilon, ocr_output, blinded, expires
                FROM challenges
                WHERE id = ?
                """,
                (challenge_id,),
            ).fetchone()
            if row:
                conn.execute("DELETE FROM challenges WHERE id = ?", (challenge_id,))
        return dict(row) if row else None

    def prune_expired_challenges(self, now_ts: float) -> int:
        """Delete expired challenges from the challenges table."""
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM challenges WHERE expires < ?", (now_ts,))
            return cur.rowcount

    def log_experiment(
        self,
        token: str,
        epsilon: float,
        ocr_output: str,
        bot_blinded: int,
        human_ok: int,
        site_key: str,
    ) -> None:
        """Insert a verification or benchmark trial into the experiments table."""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO experiments (token, epsilon, ocr_output, bot_blinded, human_ok, site_key)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    token,
                    float(epsilon),
                    ocr_output,
                    int(bot_blinded),
                    int(human_ok),
                    site_key,
                ),
            )

    def fetch_experiments(self, site_key: str | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        """Retrieve experiment rows for analytics and visualization."""
        query = (
            "SELECT id, token, epsilon, ocr_output, bot_blinded, human_ok, site_key, ts "
            "FROM experiments"
        )
        params: list[Any] = []
        if site_key:
            query += " WHERE site_key = ?"
            params.append(site_key)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._tx() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
