import hashlib
import json
import os
import secrets
import threading
import time
import uuid
from pathlib import Path

TOKEN_DAYS = 7
ALL = "*"  # Marks access to every dataset


def _hash(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1).hex()


class Users:
    """Keeps the users, their dataset access and their login tokens, in one JSON file."""

    def __init__(self, root: Path) -> None:
        self.path = root / "users.json"
        self._lock = threading.Lock()
        self._data = json.loads(self.path.read_text()) if self.path.exists() else {"users": {}, "tokens": {}}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        staging = self.path.with_suffix(".tmp")
        staging.write_text(json.dumps(self._data, indent=1))
        os.replace(staging, self.path)

    @staticmethod
    def public(user: dict) -> dict:
        """Returns what the UI may see of a user."""
        return {k: user[k] for k in ("user_id", "email", "username", "is_admin", "is_active", "datasets")}

    def register(self, email: str, password: str, username: str = "") -> dict:
        """Adds a user (the first one is an admin with access to every dataset). Raises ValueError."""
        email = email.strip().lower()
        if "@" not in email or len(password) < 8:
            raise ValueError("Give a valid email and a password of at least 8 characters.")
        with self._lock:
            if any(u["email"] == email for u in self._data["users"].values()):
                raise ValueError("An account with this email already exists.")
            first = not self._data["users"]
            salt = secrets.token_hex(16)
            user = {"user_id": uuid.uuid4().hex, "email": email, "username": username or email.split("@")[0],
                    "salt": salt, "password": _hash(password, salt), "is_admin": first, "is_active": True,
                    "datasets": [ALL] if first else []}
            self._data["users"][user["user_id"]] = user
            self._save()
        return self.public(user)

    def login(self, email: str, password: str) -> dict:
        """Returns a new token for the user. Raises ValueError."""
        email = email.strip().lower()
        with self._lock:
            user = next((u for u in self._data["users"].values() if u["email"] == email), None)
            if user is None or not secrets.compare_digest(user["password"], _hash(password, user["salt"])):
                raise ValueError("Wrong email or password.")
            if not user["is_active"]:
                raise ValueError("This account is deactivated.")
            token, expires = secrets.token_urlsafe(32), time.time() + TOKEN_DAYS * 86400
            self._data["tokens"][token] = {"user_id": user["user_id"], "expires": expires}
            self._save()
        return {"access_token": token, "token_type": "bearer",
                "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires))}

    def logout(self, token: str) -> None:
        with self._lock:
            if self._data["tokens"].pop(token, None) is not None:
                self._save()

    def for_token(self, token: str | None) -> dict | None:
        """Returns the active user a token belongs to, or None."""
        entry = self._data["tokens"].get(token or "")
        if entry is None or entry["expires"] < time.time():
            return None
        user = self._data["users"].get(entry["user_id"])
        return user if user and user["is_active"] else None

    def get(self, user_id: str) -> dict | None:
        return self._data["users"].get(user_id)

    def all(self) -> list[dict]:
        return list(self._data["users"].values())

    def update(self, user_id: str, changes: dict) -> dict:
        """Applies the allowed changes (username, is_active, is_admin, datasets). Raises KeyError."""
        with self._lock:
            user = self._data["users"][user_id]
            for key in ("username", "is_active", "is_admin", "datasets"):
                if key in changes and changes[key] is not None:
                    user[key] = changes[key]
            self._save()
        return self.public(user)

    def change_password(self, user_id: str, current: str, new: str) -> None:
        """Changes a user's password. Raises ValueError."""
        with self._lock:
            user = self._data["users"][user_id]
            if not secrets.compare_digest(user["password"], _hash(current, user["salt"])):
                raise ValueError("The current password is wrong.")
            if len(new) < 8:
                raise ValueError("The new password needs at least 8 characters.")
            user["salt"] = secrets.token_hex(16)
            user["password"] = _hash(new, user["salt"])
            self._save()

    def delete(self, user_id: str) -> None:
        with self._lock:
            self._data["users"].pop(user_id, None)
            self._data["tokens"] = {t: e for t, e in self._data["tokens"].items() if e["user_id"] != user_id}
            self._save()

    @staticmethod
    def can_use(user: dict, dataset: str) -> bool:
        return user["is_admin"] or ALL in user["datasets"] or dataset in user["datasets"]
