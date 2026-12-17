"""Settings for two configurations: LOCAL (sqlite, local files) and HYBRID
(postgres, object storage, auth). Everything is environment driven so switching
never requires a code change.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent  # backend/.. -> repo root
CONTRACTS = ROOT / "contracts"
PROFILE = Path(os.environ.get("SCENTINEL_PROFILE", ROOT / "hardware.profile.example.json"))

DATA_DIR = Path(os.environ.get("SCENTINEL_DATA_DIR", ROOT / "local-data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path(os.environ.get("SCENTINEL_MODELS_DIR", DATA_DIR / "models"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# DATABASE_URL wins (Supabase/RDS); SCENTINEL_DB stays for compatibility; SQLite
# is the default so local development needs no external service.
DATABASE_URL = (
    os.environ.get("DATABASE_URL")
    or os.environ.get("SCENTINEL_DB")
    or f"sqlite:///{(DATA_DIR / 'scentinel.db').as_posix()}"
)
if DATABASE_URL.startswith("postgres://"):  # SQLAlchemy wants postgresql://
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

DEVICE_KEY = os.environ.get("SCENTINEL_DEVICE_KEY", "dev-local-key")
STALE_AFTER_S = int(os.environ.get("SCENTINEL_STALE_S", "10"))

# ---------------------------------------------------------------- auth ------
# LOCAL: SCENTINEL_ALLOW_DEV_AUTH=1 accepts the literal token "dev".
# HYBRID: SUPABASE_JWKS_URL (asymmetric, the only accepted mode), plus the
# Supabase project URL and secret key. SUPABASE_JWT_SECRET exists only so the
# automated tests can sign a token locally; hybrid validation rejects it.
ALLOW_DEV_AUTH = os.environ.get("SCENTINEL_ALLOW_DEV_AUTH", "1") == "1"
DEV_AUTH_TOKEN = os.environ.get("SCENTINEL_DEV_TOKEN", "dev")
# test-only: HS256 signing key used by backend/tests. Never a hybrid credential.
JWT_SECRET = os.environ.get("SUPABASE_JWT_SECRET", "")
JWT_AUDIENCE = os.environ.get("SUPABASE_JWT_AUD", "")
JWT_ISSUER = os.environ.get("SUPABASE_JWT_ISSUER", "")
JWKS_URL = os.environ.get("SUPABASE_JWKS_URL", "")

# ---------------------------------------------------------------- limits ----
MAX_BODY_BYTES = int(os.environ.get("SCENTINEL_MAX_BODY_BYTES", "65536"))
RATE_LIMIT_PER_MINUTE = int(os.environ.get("SCENTINEL_RATE_LIMIT", "600"))
AUTH_RATE_LIMIT_PER_MINUTE = int(os.environ.get("SCENTINEL_AUTH_RATE_LIMIT", "300"))
# Telemetry is one device posting at 1 Hz: its budget is per device and larger
# than the shared dashboard budget.
DEVICE_RATE_LIMIT_PER_MINUTE = int(os.environ.get("SCENTINEL_DEVICE_RATE_LIMIT", "1200"))

# ------------------------------------------------------------- storage ------
# local | supabase
STORAGE_BACKEND = os.environ.get("SCENTINEL_STORAGE", "local").lower()
SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
# Modern Supabase: publishable/secret API keys. The legacy service_role JWT is
# not accepted; the secret key stays server-side only.
SUPABASE_SECRET_KEY = os.environ.get("SUPABASE_SECRET_KEY", "")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")  # legacy, unused
SUPABASE_BUCKET = os.environ.get("SUPABASE_MODEL_BUCKET", "scentinel-models")

# ------------------------------------------------------------ retention -----
# Ordinary monitoring samples are aggregated and then dropped after this many
# days. Collection / response-test / incident samples are never touched.
MONITORING_RETENTION_DAYS = int(os.environ.get("SCENTINEL_MONITORING_RETENTION_DAYS", "7"))
RETENTION_BUCKET_MINUTES = int(os.environ.get("SCENTINEL_RETENTION_BUCKET_MIN", "60"))

# ---------------------------------------------------------------- alarm -----
ALARM_POLICY_PATH = Path(os.environ.get(
    "SCENTINEL_ALARM_POLICY", ROOT / "backend" / "app" / "policies" / "alarm_policy.v1.json"))

# ---------------------------------------------------------------- cors ------
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
for _origin in os.environ.get("SCENTINEL_CORS_ORIGINS", "").split(","):
    if _origin.strip():
        CORS_ORIGINS.append(_origin.strip())


# ------------------------------------------------------------ fail-closed ---
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def _is_local_origin(origin: str) -> bool:
    host = origin.split("://")[-1].split(":")[0].lower()
    return host in _LOCAL_HOSTS


PLACEHOLDER_MARKERS = ("PROJECT_REF", "YOUR_", "CHANGEME", "REPLACE-WITH", "RANDOM_KEY",
                       "<", ">", "EXAMPLE")
SECRET_KEY_MIN = 40


def _placeholder(value: str) -> bool:
    upper = (value or "").upper()
    return any(marker in upper for marker in PLACEHOLDER_MARKERS)


def validate_runtime(env: dict) -> list[str]:
    """Return configuration problems. Empty list means safe to start.

    A hybrid-looking deployment (remote database, object storage, non-local
    CORS, TLS/auth vars) must never silently fall back to the dev auth bypass.
    """
    problems: list[str] = []
    db_url = env.get("DATABASE_URL") or env.get("SCENTINEL_DB") or ""
    storage = (env.get("SCENTINEL_STORAGE") or "local").lower()
    dev_auth = (env.get("SCENTINEL_ALLOW_DEV_AUTH") or "1") == "1"
    jwt_secret = env.get("SUPABASE_JWT_SECRET") or ""
    jwks = env.get("SUPABASE_JWKS_URL") or ""
    aud = env.get("SUPABASE_JWT_AUD") or ""
    iss = env.get("SUPABASE_JWT_ISSUER") or ""
    secret_key = env.get("SUPABASE_SECRET_KEY") or ""
    db_url = db_url or ""
    origins = [o.strip() for o in (env.get("SCENTINEL_CORS_ORIGINS") or "").split(",") if o.strip()]

    hybrid_signals = []
    if db_url.startswith(("postgresql", "postgres://")):
        hybrid_signals.append("postgres database")
    if storage == "supabase":
        hybrid_signals.append("supabase storage")
    if any(not _is_local_origin(o) for o in origins):
        hybrid_signals.append("non-local CORS origin")
    if jwks:
        hybrid_signals.append("jwks auth")

    if hybrid_signals:
        if dev_auth:
            problems.append(
                "SCENTINEL_ALLOW_DEV_AUTH=1 with hybrid configuration ("
                + ", ".join(hybrid_signals) + "): the dev bypass must be off")
        if not jwks:
            problems.append("hybrid configuration requires SUPABASE_JWKS_URL (asymmetric "
                            "verification); a shared JWT secret is not accepted")
        if jwt_secret:
            problems.append("SUPABASE_JWT_SECRET is set in hybrid mode; remove it, hybrid "
                            "verification is JWKS-only")
        if not aud:
            problems.append("SUPABASE_JWT_AUD is required in hybrid mode")
        if not iss:
            problems.append("SUPABASE_JWT_ISSUER is required in hybrid mode")
        if storage == "supabase" and not secret_key:
            problems.append("SCENTINEL_STORAGE=supabase without SUPABASE_SECRET_KEY")
        if env.get("SUPABASE_SERVICE_ROLE_KEY"):
            problems.append("SUPABASE_SERVICE_ROLE_KEY is legacy; use SUPABASE_SECRET_KEY")
        if not db_url.startswith(("postgresql", "postgres://")) and storage == "supabase":
            problems.append("supabase storage with a non-PostgreSQL DATABASE_URL")

    if env.get("SCENTINEL_DEVICE_KEY") in (None, "", "dev-local-key") and not dev_auth:
        problems.append("default device key in a deployment with dev auth disabled")

    if env.get("SUPABASE_URL") and not env.get("SUPABASE_URL", "").startswith("https://"):
        problems.append("SUPABASE_URL must be https")
    if secret_key and not secret_key.startswith("sb_secret_"):
        problems.append("SUPABASE_SECRET_KEY must be a modern secret key (sb_secret_...)")
    if secret_key and len(secret_key) < SECRET_KEY_MIN:
        problems.append("SUPABASE_SECRET_KEY looks like a placeholder (too short)")

    for name in ("DATABASE_URL", "SCENTINEL_DB", "SUPABASE_URL", "SUPABASE_JWKS_URL",
                 "SCENTINEL_DEVICE_KEY"):
        value = env.get(name) or ""
        if value and _placeholder(value):
            problems.append(f"{name} still contains a placeholder value")

    if db_url.startswith("postgresql") and "pooler.supabase.com:5432" in db_url:
        pass  # session pooler on 5432 is the supported configuration
    if db_url.startswith("postgresql") and ":6543" in db_url and "pooler" in db_url:
        problems.append("transaction pooler (6543) is not the configured mode; use the "
                        "session pooler on 5432")

    return problems
