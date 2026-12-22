from sqlalchemy import (Column, String, Float, DateTime, ForeignKey,
                        Integer, UniqueConstraint)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
import uuid
from datetime import datetime
from app.db.base_class import Base

class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    name = Column(String, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Extended Profile
    whatsapp_number = Column(String, nullable=True)
    address = Column(String, nullable=True)
    blood_type = Column(String, nullable=True)
    emergency_contact_name = Column(String, nullable=True)
    emergency_contact_phone = Column(String, nullable=True)
    notify_sms = Column(String, nullable=True, default="true")
    notify_email = Column(String, nullable=True, default="true")
    notify_report_ready = Column(String, nullable=True, default="true")
    notify_high_risk = Column(String, nullable=True, default="true")

    reports = relationship("Report", back_populates="owner", cascade="all, delete")
    health_metrics = relationship("HealthMetric", back_populates="owner", cascade="all, delete")
    emergency_contacts = relationship("EmergencyContact", back_populates="user", cascade="all, delete")
    medications = relationship("Medication", back_populates="user", cascade="all, delete")
    api_tokens = relationship("ApiToken", back_populates="user", cascade="all, delete")
    alerts = relationship("Alert", back_populates="user", cascade="all, delete")

class Report(Base):
    __tablename__ = "reports"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    # Where the uploaded bytes were written, and NULL once they have been
    # extracted and deleted - which is the normal state for anything
    # uploaded after extraction moved into the upload request.
    #
    # Nullable, where it used to be NOT NULL, because the file is scratch
    # space rather than storage. On Cloud Run and Render the filesystem is
    # ephemeral and not shared between instances, so a path written by one
    # request is not readable by the next: it may land on another instance,
    # or after a scale-to-zero restart. Keeping the path and re-reading it
    # later is exactly the bug this column's nullability records.
    file_url = Column(String, nullable=True)
    file_type = Column(String, nullable=False)

    # The extracted document, page by page:
    #   [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}]
    #
    # This is the durable copy. Everything downstream - chunking, citations,
    # metric extraction, the agent graph - reads it from here rather than
    # from disk, so processing a report no longer depends on which instance
    # served the upload.
    #
    # JSONB rather than two columns of text: the page boundaries are what
    # page-level citations are built on, and flattening them to one string
    # would throw away the thing that makes a citation checkable. The joined
    # text is derived with join_pages() rather than stored beside it, so
    # there is one source of truth and no way for the two to disagree.
    pages = Column(JSONB, nullable=True)

    # When extraction ran. NULL means it has not - a row from before this
    # change, which app/api/endpoints/ai.py backfills on first use.
    extracted_at = Column(DateTime, nullable=True)

    # Page count, denormalised so a listing does not have to load the text.
    page_count = Column(Integer, nullable=True)
    # SHA-256 of the uploaded bytes, so re-uploading the same file returns the
    # existing report instead of paying for extraction and analysis again.
    #
    # Scoped per user, not globally. Two people may legitimately upload the
    # same file - a public health leaflet, a shared family report - and
    # matching across accounts would both merge their records and let one user
    # learn that another holds a given file. Nullable because rows written
    # before this column existed have no hash; those simply never dedupe.
    content_sha256 = Column(String(64), nullable=True, index=True)
    uploaded_at = Column(DateTime, default=datetime.utcnow)

    # When the samples were collected, read off the document itself - not when
    # the file reached us, which is what uploaded_at records.
    #
    # The two are the same only for a report uploaded the day it was issued.
    # Upload a year of old reports in one sitting and every uploaded_at lands
    # within the same minute, so a trend built on it is a flat line with the
    # readings in whatever order they happened to be uploaded.
    #
    # Nullable, and it stays nullable: a report may not state a date, OCR may
    # not recover it, and the extractor may not find it. Callers fall back to
    # uploaded_at, which is the old behaviour and never worse than it.
    report_date = Column(DateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint("user_id", "content_sha256",
                         name="uq_reports_user_content"),
    )

    owner = relationship("User", back_populates="reports")
    health_metrics = relationship("HealthMetric", back_populates="report", cascade="all, delete")

class HealthMetric(Base):
    __tablename__ = "health_metrics"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    report_id = Column(UUID(as_uuid=True), ForeignKey("reports.id"), nullable=False)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    metric_name = Column(String, index=True, nullable=False)
    metric_value = Column(Float, nullable=True)
    unit = Column(String, nullable=True)
    recorded_at = Column(DateTime, default=datetime.utcnow)

    report = relationship("Report", back_populates="health_metrics")
    owner = relationship("User", back_populates="health_metrics")

class EmergencyContact(Base):
    __tablename__ = "emergency_contacts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    name = Column(String, nullable=False)
    phone_number = Column(String, nullable=False)
    relation = Column(String, nullable=True)

    user = relationship("User", back_populates="emergency_contacts")

class Medication(Base):
    __tablename__ = "medications"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    medicine_name = Column(String, nullable=False)
    dosage = Column(String, nullable=False)
    time = Column(String, nullable=False)  # Cron format or simple HH:MM string
    start_date = Column(DateTime, nullable=False)
    end_date = Column(DateTime, nullable=True)

    user = relationship("User", back_populates="medications")

class AgentLog(Base):
    """Tracks each agent's execution lifecycle per report for full observability."""
    __tablename__ = "agent_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    report_id = Column(UUID(as_uuid=True), ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True)
    agent_name = Column(String, nullable=False)             # e.g. "ReportAnalyzerAgent"
    status = Column(String, nullable=False)                 # "started" | "completed" | "failed"
    message = Column(String, nullable=True)                 # Optional detail / error text
    duration_ms = Column(Float, nullable=True)              # Execution time in milliseconds
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)


class ApiToken(Base):
    """A long-lived per-user token, for clients that cannot hold a login cookie.

    The web app authenticates with a short-lived JWT in an HttpOnly cookie,
    which suits a browser and nothing else. An MCP client is a separate
    process on the user's machine: it is configured once, runs unattended and
    has no way to complete a login form, so it needs a credential it can be
    given and keep.

    Only the SHA-256 of the token is stored, so a copy of this table does not
    let its holder call the API. The plaintext is shown once, when the token
    is minted, and is not recoverable afterwards.

    Why SHA-256 and not bcrypt, when passwords here use bcrypt
    ---------------------------------------------------------
    bcrypt exists to make guessing a *low-entropy human-chosen* secret slow.
    These tokens are 32 bytes from `secrets.token_urlsafe`, so there is
    nothing to guess: brute force is infeasible by the key space alone, and a
    work factor would buy no security. It would cost something, though -
    bcrypt is deliberately slow, and every MCP tool call pays it on the way
    in. A fast hash is the right tool for a high-entropy secret.

    This is not an argument for hashing passwords with SHA-256, where the
    entropy assumption does not hold.
    """
    __tablename__ = "api_tokens"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)

    # What the user called it ("Claude Desktop, laptop"), so a token can be
    # revoked by the thing that holds it rather than by an opaque id.
    name = Column(String, nullable=False)

    # Hex SHA-256 of the plaintext. Unique so two tokens cannot collide
    # silently, and indexed because every authenticated MCP call looks a
    # token up by exactly this column.
    token_hash = Column(String(64), nullable=False, unique=True, index=True)

    # The first few characters of the token's *random part*, kept in the clear
    # so the user can tell two tokens apart in a list. Not the leading
    # "careai_pat_", which every token shares and which would identify
    # nothing. Short enough to be useless to anyone who steals this table.
    prefix = Column(String(12), nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_used_at = Column(DateTime, nullable=True)

    # Set rather than deleted, so a revoked token stays visible as having
    # existed. Authentication refuses any token with this set.
    revoked_at = Column(DateTime, nullable=True)

    user = relationship("User", back_populates="api_tokens")


class Alert(Base):
    """A record that CareAI raised a health alert for a user.

    Before this table the alert existed only as a side effect: the emergency
    agent sent an email and some SMS, logged a line, and returned. The risk
    level was never persisted either, so there was no way to answer "what has
    this patient been alerted about?" without re-running the pipeline over
    every report. `get_latest_alerts` needs that answer, and deriving it at
    read time from today's reference ranges would be a different claim - what
    *would* alarm us now, not what the patient was actually told.

    An alert outlives the report that caused it. `report_id` is nullable with
    ON DELETE SET NULL, and `risk_level` and `reason` are copies rather than
    lookups, because deleting a report should not erase the record that
    someone was warned. A patient who asks "why was I called?" is owed that
    record even after they have tidied up their files.
    """
    __tablename__ = "alerts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    report_id = Column(UUID(as_uuid=True),
                       ForeignKey("reports.id", ondelete="SET NULL"),
                       nullable=True, index=True)

    # "HIGH". Stored as given rather than as an enum: the pipeline's own risk
    # vocabulary lives in app/core/reference_ranges.py and a column that
    # disagreed with it would be worse than a string.
    risk_level = Column(String, nullable=False)

    # Why, in the measured terms the risk floor uses, e.g.
    # "glucose: critical; blood_pressure_systolic: elevated". Taken from the
    # parsed values, not from the model's prose, so it cannot be talked out
    # of saying what was wrong.
    reason = Column(String, nullable=True)

    # What was attempted, e.g. "email:1; sms:2".
    channels = Column(String, nullable=True)

    # "mock" while the SMS and email services are stubs that log and return
    # True, which is what they do today. A row saying "sent" would be a
    # claim this system cannot currently support; see
    # app/notifications/sms_service.py.
    delivery = Column(String, nullable=False, default="mock")

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    user = relationship("User", back_populates="alerts")
