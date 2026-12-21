from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "CareAI"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    ENVIRONMENT: str = "development"  # "production" in prod

    # Exactly which origins may call this API with credentials. A wildcard
    # is refused at startup rather than accepted: the CORS spec forbids
    # `Access-Control-Allow-Origin: *` together with credentials, so "*"
    # here would not loosen the policy, it would silently break every
    # logged-in request. See app/main.py.
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000"]

    # The frontend and the API sit on different domains in the deployment
    # (Vercel and Cloud Run), so the login cookie needs SameSite=None to be
    # sent at all - and SameSite=None is only honoured on a Secure cookie,
    # which is why this follows ENVIRONMENT rather than being independent.
    # Locally there is no HTTPS, so Lax is both correct and the only option
    # that works. Set this to "lax" in production only if the frontend and
    # API end up on the same parent domain.
    COOKIE_SAMESITE: str = ""   # "" means: derive from ENVIRONMENT

    # Set when the API runs behind a load balancer that overwrites
    # X-Forwarded-For (Cloud Run, Render, any reverse proxy you control).
    # Off by default: trusting that header with nothing in front lets any
    # caller claim any IP and walk straight past the rate limits.
    TRUST_PROXY_HEADERS: bool = False

    # Rate limits, as slowapi strings. Login is per IP because there is no
    # user yet; the rest key on the user id when there is one.
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_LOGIN: str = "10/minute"
    RATE_LIMIT_REGISTER: str = "5/minute"
    RATE_LIMIT_UPLOAD: str = "30/hour"
    RATE_LIMIT_LLM: str = "60/hour"
    
    # The app connects with DATABASE_URL alone. There used to be a
    # POSTGRES_USER / PASSWORD / SERVER / PORT / DB set beside it, declared
    # without defaults and therefore required to boot, that nothing ever
    # read - every caller that needed the app to import, the test suite and
    # the eval harness included, had to invent five values to get past the
    # check. Deleting them cut the settings a deployment must supply from
    # ten to four.
    DATABASE_URL: str
    
    SECRET_KEY: str
    ALGORITHM: str
    ACCESS_TOKEN_EXPIRE_MINUTES: int
    
    # Retrieval index: "faiss" keeps the index in two local files next to
    # the process; "pgvector" keeps it in Postgres.
    #
    # The default stays faiss on purpose. A fresh clone and the CI retrieval
    # gate both run with no database at all - the blocking job is
    # `--stages index,retrieval,fhir` on a runner with no Postgres - so a
    # hard switch here would break the gate that proves this migration
    # changed nothing. Production sets VECTOR_BACKEND=pgvector, because a
    # local file does not survive a container restart on Cloud Run or
    # Render. See app/agents/pgvector_store.py.
    VECTOR_BACKEND: str = "faiss"

    # Optional override for the retrieval connection. Left empty, the store
    # derives a psycopg DSN from DATABASE_URL; set this to point retrieval
    # at a different host from the app's own database.
    PGVECTOR_DSN: str = ""

    # Which runtime produces embeddings. "fastembed" is ONNX; the
    # alternative, "sentence-transformers", is the original torch stack.
    #
    # Same model and the same numbers either way - all-MiniLM-L6-v2, 384
    # dimensions, measured at cosine 1.0 against each other. The difference
    # is operational: the torch stack is ~1.4 GB of site-packages, ~30s of
    # cold start and ~446 MB resident, none of which fits a free container.
    #
    # sentence-transformers is no longer in requirements.txt, so choosing it
    # needs `pip install sentence-transformers torch` first.
    EMBEDDING_BACKEND: str = "fastembed"

    # Storage
    UPLOAD_DIR: str = "./uploads"
    MAX_UPLOAD_SIZE_MB: int = 10

    # AI Config
    OPENAI_API_KEY: str | None = None
    OPENAI_API_BASE: str | None = None
    # Model name sent to the OpenAI-compatible endpoint (LM Studio ignores it,
    # OpenAI / other providers need a real model id).
    LLM_MODEL: str = "gpt-4o-mini"
    # Ceiling on reply length for every agent call (see agents/llm_client.py).
    # The agents return a short JSON object or a few paragraphs, so 1500 is
    # generous; it exists to stop a provider pricing each request at the
    # model's full 16k output window, which makes a key with modest credit
    # refuse every call. Raise it if the truncation warning ever fires.
    LLM_MAX_TOKENS: int = 1500

    # Ask the provider not to let the model think before answering.
    #
    # A reasoning model writes its thinking into a channel that
    # `message.content` leaves out, and spends LLM_MAX_TOKENS doing it. Every
    # agent here parses JSON out of `content`, so a long enough think returns
    # an empty reply and the agent falls back - on the deployment this read as
    # "Automated analysis could not be completed" for abnormal reports, the
    # ones that need the most thinking, while healthy ones worked.
    #
    # Measured on the same model and report, analysing nothing differently:
    #   reasoning on   27.5s, 1397 reasoning tokens, empty content, fallback
    #   reasoning off   1.7s,    0 reasoning tokens, valid JSON, risk "High"
    #
    # Off by default because the field is OpenRouter's extension to the
    # OpenAI schema; providers that do not know it may reject the request
    # outright. Turn it on when OPENAI_API_BASE is OpenRouter and the model
    # reasons - it is the difference between a free model this app can use
    # and one it cannot.
    LLM_DISABLE_REASONING: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
