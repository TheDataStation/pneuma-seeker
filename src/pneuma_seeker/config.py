import os
from pathlib import Path

# Maps each provider to its OpenAI-compatible endpoint and key variable.
PROVIDER_ENDPOINTS = {
    "openai": (None, "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY"),
    "google": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GOOGLE_API_KEY"),
}
DATA_NOTE_KINDS = {"status_column", "spelling_variants", "shared_prefix", "not_a_number", "not_a_date", "twin_columns"}


def load_env_file(path: Path = Path(".env")) -> None:
    """Sets the variables a .env file names that the environment does not already have."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class Config:
    def __init__(self) -> None:
        load_env_file()
        env = os.environ.get
        self.MODEL = env("MODEL", "")
        self.PROVIDER = env("PROVIDER", "openai")
        self.EFFORT = env("EFFORT", "medium")
        self.HARNESS = env("HARNESS", "goose")
        self.CLAUDE_TOKEN_FILE = env("CLAUDE_TOKEN_FILE", "")
        default_url, key_name = PROVIDER_ENDPOINTS.get(self.PROVIDER, (None, f"{self.PROVIDER.upper()}_API_KEY"))
        self.BASE_URL = env("BASE_URL", "") or default_url
        self.API_KEY = env(key_name, "") or "unused"
        self.DESCRIPTIONS_FILE = env("DESCRIPTIONS_FILE", "")
        self.STATE_ROOT = Path(env("SEEKER_STATE_ROOT", str(Path.home() / ".pneuma_seeker")))
        self.SEEKER_URL = env("SEEKER_URL", "http://127.0.0.1:8770")

        # Fixes the remaining choices; these are not settings.
        self.TABLE_DESCRIPTION_EFFORT = "low"
        self.TABLE_DISCOVERY_MAX_COLUMNS = 50
        self.TABLE_DISCOVERY_GROUP_MAX_NAMES = 100
        self.TABLE_DISCOVERY_BATCH_TOKENS = 1500
        self.M1_WINDOW_BATCHES = 5
        self.M1_EMPTY_WINDOWS = 1
        self.M1_TOKEN_BUDGET = 300_000
        self.LIST_TABLES_MAX = 30  # Searches larger datasets instead of listing them
        self.DATA_NOTES_MAX = 3  # Caps the data notes on one probe
        self.DATA_NOTE_KINDS = set(DATA_NOTE_KINDS)
        self.AGENT_MAX_TURNS = 60
        self.AGENT_TIMEOUT_S = 900.0

    @property
    def index_root(self) -> Path:
        return self.STATE_ROOT / "indices"

    @property
    def workspace_root(self) -> Path:
        return self.STATE_ROOT / "workspaces"
