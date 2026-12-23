"""
Seed the public demo account with a patient whose kidney function declines.

Run against a local stack:    python scripts/seed_demo_account.py
Run against production:       python scripts/seed_demo_account.py --api https://careai-api.onrender.com

Someone evaluating this project will not upload a lab report. They will click
the live link, and whatever is on the screen in the next ten seconds is the
project. An empty dashboard behind a login wall says nothing, so there is a
demo account, and this is what fills it.

WHY THIS PATIENT
SYN0039 is four years of renal decline: creatinine 1.42 -> 3.50 mg/dL,
haemoglobin 12.4 -> 10.4 g/dL, blood pressure 137/88 -> 168/103, with the risk
assessment crossing from Medium to High partway through. That arc is the whole
product in one chart - a slope no single report shows, which is the argument
for storing readings over time at all. A healthy patient would demo a system
that says "everything is normal" five times.

Six of the twenty-eight reports are seeded, spread across the four years. Six
points draw the slope; twenty-eight would cost twenty-two more LLM calls to
draw the same line.

WHY OVER HTTP AND NOT STRAIGHT INTO THE DATABASE
Writing rows directly would be faster and would prove nothing. Going through
the real endpoints means the demo data is produced by the same extraction,
retrieval, risk assessment and alerting the application runs for any user - so
if this script succeeds, that path works in the environment it ran against.
It is a smoke test that leaves its output on display.

RE-RUNNING IS SAFE
Uploads deduplicate server-side on content hash per user, so re-running does
not create second copies. Processing is skipped for any report whose
collection date is already in the trend data - that is the only reliable
"already done" signal available from outside, and it keeps a repeat run from
spending another six LLM calls to compute what is already there.

--reset deletes the demo's reports first and rebuilds them. The demo is a
live account with a published password: anyone can sign in and delete things,
and a seeded demo with no way back to a known state is a demo that decays.

The account holds synthetic data only. Nothing in this file is a real person,
a real reading, or a real credential.
"""
import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date
from http.cookiejar import CookieJar

# The repo root, so the synthetic reports can be found from anywhere.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS = os.path.join(ROOT, "eval", "data", "reports")

DEMO_EMAIL = "demo@careai.app"
DEMO_PASSWORD = "CareAI-Demo-2026!"
DEMO_NAME = "Sana Gupta (Demo)"

# Six points across four years of decline. The last two are the ones that
# read High, including the critical creatinine the demo should open on.
PATIENT = "SYN0039"
PICKS = ["R01", "R06", "R12", "R18", "R22", "R28"]

TIMEOUT = 600  # An analysis on a cold free-tier instance can take minutes.

# Waking a sleeping free-tier container takes about a minute, and the first
# attempts are answered by the edge with a 502. Six tries a minute apart is
# generous enough for a cold start and short enough to fail a real outage.
GATEWAY_RETRIES = 6
GATEWAY_WAIT = 60


class Api:
    """The demo user's session, cookie and all.

    Auth is an httpOnly cookie, not a bearer token, so this keeps a cookie jar
    rather than passing an Authorization header around.
    """

    def __init__(self, base):
        self.base = base.rstrip("/") + "/api/v1"
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(CookieJar()))

    def _send(self, path, body=None, headers=None, method=None):
        """One request, retried while the host is still waking up.

        On a free tier the first request after an idle period is answered by
        the platform's edge, not the application: a 502 with an HTML error
        page, often before the container has finished starting. It is
        indistinguishable from a real outage except that it clears by itself,
        so the only correct response is to wait and ask again.

        Retrying is restricted to gateway errors. A 4xx is a bug in this
        script or a rejected request, and asking five more times would only
        bury the message that says which.
        """
        for attempt in range(1, GATEWAY_RETRIES + 1):
            request = urllib.request.Request(
                self.base + path, data=body, headers=headers or {},
                method=method or ("POST" if body else "GET"))
            try:
                with self.opener.open(request, timeout=TIMEOUT) as response:
                    text = response.read().decode()
                    return response.status, (json.loads(text) if text else {})
            except urllib.error.HTTPError as e:
                if e.code not in (502, 503, 504) or attempt == GATEWAY_RETRIES:
                    return e.code, e.read().decode()[:400]
                reason = f"HTTP {e.code}"
            except urllib.error.URLError as e:
                if attempt == GATEWAY_RETRIES:
                    raise SystemExit(f"cannot reach {self.base}: {e.reason}")
                reason = str(e.reason)

            print(f"  host not ready ({reason}); waiting {GATEWAY_WAIT}s "
                  f"[{attempt}/{GATEWAY_RETRIES - 1}]")
            time.sleep(GATEWAY_WAIT)

    def json(self, path, payload=None, method=None):
        if payload is None:
            return self._send(path, method=method)
        return self._send(path, json.dumps(payload).encode(),
                          {"Content-Type": "application/json"}, method)

    def form(self, path, fields):
        return self._send(path, urllib.parse.urlencode(fields).encode(),
                          {"Content-Type": "application/x-www-form-urlencoded"})

    def upload(self, path, file_path):
        boundary = "----careai-seed-" + uuid.uuid4().hex
        name = os.path.basename(file_path)
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        with open(file_path, "rb") as f:
            payload = f.read()
        body = b"".join([
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{name}"\r\nContent-Type: {content_type}\r\n\r\n'.encode(),
            payload,
            f"\r\n--{boundary}--\r\n".encode(),
        ])
        return self._send(
            path, body,
            {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def sign_in(api):
    """Create the demo account, or sign in to the one already there."""
    status, body = api.json("/auth/register", {
        "email": DEMO_EMAIL, "password": DEMO_PASSWORD, "name": DEMO_NAME})
    if status == 200:
        print(f"  created {DEMO_EMAIL}")
    elif status in (400, 409):
        print(f"  {DEMO_EMAIL} exists already")
    else:
        raise SystemExit(f"register failed ({status}): {body}")

    status, body = api.form("/auth/login", {
        "username": DEMO_EMAIL, "password": DEMO_PASSWORD})
    if status != 200:
        raise SystemExit(
            f"login failed ({status}): {body}\n"
            "If the account exists with a different password, delete the user "
            "and re-run - this script does not reset passwords.")
    print("  signed in")


def reset(api):
    """Delete the demo account's reports so the next seed rebuilds them.

    The demo is a live account that anyone with the published password can
    sign into and change, so there has to be a way back to a known state.
    Deleting a report cascades to its readings, chunks, agent logs and alerts,
    which is also what makes re-seeding through a different code path
    possible - the first version of this script used the legacy summary
    endpoint and left an agent-less demo behind.

    Only the demo account's own reports, and only through the same ownership
    check any user's delete goes through.
    """
    status, rows = api.json("/reports/my-reports")
    if status != 200 or not isinstance(rows, list):
        raise SystemExit(f"cannot list the demo's reports ({status}): {rows}")
    if not rows:
        print("  nothing to reset")
        return
    for row in rows:
        code, _ = api.json(f"/reports/{row['id']}", method="DELETE")
        if code not in (200, 204):
            raise SystemExit(f"could not delete report {row['id']} ({code})")
    print(f"  reset: deleted {len(rows)} reports and everything under them")


def chosen_reports():
    """The picked reports with their ground truth, oldest first.

    Chronological order matters: each analysis compares against the readings
    already stored, so loading these newest-first would have the first report
    'improving' from a reading taken four years later.
    """
    picked = []
    for suffix in PICKS:
        stem = f"{PATIENT}-{suffix}"
        truth_path = os.path.join(REPORTS, PATIENT, stem + ".json")
        if not os.path.exists(truth_path):
            raise SystemExit(f"missing synthetic report: {truth_path}")
        with open(truth_path) as f:
            truth = json.load(f)
        picked.append({
            "stem": stem,
            "pdf": os.path.join(REPORTS, PATIENT, stem + ".pdf"),
            "collected_on": truth["collected_on"],
            "risk": truth.get("expected_risk"),
            "creatinine": next((m["value"] for m in truth["metrics"]
                                if m["name"] == "creatinine"), None),
        })
    picked.sort(key=lambda r: r["collected_on"])
    return picked


def dates_on_chart(api):
    """Collection dates already showing in the trend data.

    The trend endpoint labels every point with the date on the report it came
    from, so its labels say which reports have been through extraction.
    """
    status, trends = api.json("/metrics/trends")
    if status != 200 or not isinstance(trends, dict):
        return set()
    return {point.get("date") for series in trends.values()
            for point in series if isinstance(point, dict)}


def label_for(iso_date):
    """The trend chart's label for a date, e.g. 2022-12-21 -> Dec 21, 2022.

    Must stay in step with the format the metrics endpoint writes; if that
    changes, the skip-if-already-seeded check silently stops matching and a
    re-run pays for six analyses it did not need.
    """
    return date.fromisoformat(iso_date).strftime("%b %d, %Y")


RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}


def floor_note(risk, floor):
    """How the assessment sat against the deterministic floor for the report.

    The synthetic data's expected_risk is a floor, not an answer key: any
    critical value means High, any elevated value means Medium, and the model
    may raise that but never lower it. So a report whose values read Medium
    coming back High is the system working - a reading of creatinine 2.27
    alongside falling haemoglobin and rising blood pressure is a defensible
    escalation, and the eval's rule cannot see across metrics to make it.

    Printing it as "expected Medium" was wrong: it reported the design as a
    failure twice in six reports. Only a risk BELOW the floor is a fault, and
    it is the one worth shouting about.
    """
    if risk not in RISK_ORDER or floor not in RISK_ORDER:
        return f" (floor {floor})"
    if RISK_ORDER[risk] < RISK_ORDER[floor]:
        return f"  *** BELOW THE {floor.upper()} FLOOR - this is a bug ***"
    if RISK_ORDER[risk] > RISK_ORDER[floor]:
        return f" (raised from the {floor} floor)"
    return f" (at the {floor} floor)"


def seed(api, reports):
    already = dates_on_chart(api)
    for index, report in enumerate(reports, start=1):
        head = f"[{index}/{len(reports)}] {report['stem']} ({report['collected_on']})"

        if label_for(report["collected_on"]) in already:
            print(f"{head}: already on the chart, skipping")
            continue

        status, body = api.upload("/reports/upload", report["pdf"])
        if status not in (200, 201) or not isinstance(body, dict):
            raise SystemExit(f"{head}: upload failed ({status}): {body}")
        report_id = body.get("id")

        # process-report, not the legacy analyze-report: this is the endpoint
        # the Process button calls, and the only one that runs the agent graph.
        # Seeding through analyze-report fills the trend chart and leaves the
        # rest of the demo empty - no planner decisions, no agent trace, no
        # escalation on the High-risk reports. The multi-agent system is the
        # headline of this project; the demo has to have actually run it.
        started = time.time()
        status, body = api.json("/ai/process-report", {"report_id": report_id})
        if status != 200:
            raise SystemExit(f"{head}: processing failed ({status}): {body}")
        report["id"] = report_id
        risk = (body.get("risk_level") or body.get("risk") or "?").title()
        print(f"{head}: analysed in {time.time() - started:.0f}s "
              f"- risk {risk}{floor_note(risk, report['risk'])}")


def agent_trace(api, stored):
    """Whether the agent graph left a trace on the newest report.

    The trend chart looks identical whether the data came through the agent
    graph or the legacy summary endpoint, so the chart cannot tell you which
    ran. The per-report agent log can: it exists only if the graph executed.
    Without this check the demo could quietly go back to being a chart with no
    agents behind it, which is most of the project missing.
    """
    if not stored:
        return False
    newest = max(stored, key=lambda r: r.get("uploaded_at", ""))
    status, logs = api.json(f"/agents/logs/{newest['id']}")
    if status != 200 or not isinstance(logs, list) or not logs:
        print("  agent trace: none - the reports went through without the "
              "graph running")
        return False
    # Each agent logs twice, started and completed, so the names are collapsed
    # to the order they first appear - the path through the graph.
    path = []
    for log in logs:
        name = log.get("agent_name") or "?"
        if name not in path:
            path.append(name)
    print(f"  agent trace on the newest report: {len(logs)} log entries, "
          f"path {' -> '.join(path)}")
    return True


def report_on(api, reports):
    """Say what the demo account now shows, measured rather than assumed."""
    print("\nWhat the demo account shows now")

    reports_status, rows = api.json("/reports/my-reports")
    stored = rows if reports_status == 200 and isinstance(rows, list) else []
    print(f"  reports: {len(stored) if stored else '?'}")

    traced = agent_trace(api, stored)

    trends_status, trends = api.json("/metrics/trends")
    if trends_status != 200 or not isinstance(trends, dict):
        print("  trends: unavailable")
        return False

    expected = [label_for(r["collected_on"]) for r in reports]
    creatinine = trends.get("creatinine", [])
    labels = [point["date"] for point in creatinine]

    print(f"  metrics tracked: {', '.join(sorted(trends)) or 'none'}")
    print("  creatinine over time:")
    for point in creatinine:
        print(f"    {point['date']}  {point['value']} {point.get('unit', '')}")

    missing = [d for d in expected if d not in labels]
    if missing:
        print(f"  INCOMPLETE: no creatinine point for {', '.join(missing)}")
        return False
    if labels != sorted(labels, key=lambda d: time.strptime(d, "%b %d, %Y")):
        print("  WRONG ORDER: the chart is not in date order")
        return False

    print("\n  Every point is dated by the report it came from, not by the "
          "moment it was uploaded.")
    return traced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://localhost:8000",
                        help="Base URL of the API (default: local stack)")
    parser.add_argument("--reset", action="store_true",
                        help="Delete the demo's existing reports first, then "
                             "seed from scratch. Costs one LLM call per "
                             "report; without it, reports already on the "
                             "chart are left alone.")
    args = parser.parse_args()

    print(f"Seeding the demo account at {args.api}\n")
    api = Api(args.api)
    sign_in(api)
    if args.reset:
        reset(api)

    reports = chosen_reports()
    print(f"  {PATIENT}: {len(reports)} reports, "
          f"{reports[0]['collected_on']} to {reports[-1]['collected_on']}, "
          f"creatinine {reports[0]['creatinine']} -> {reports[-1]['creatinine']} mg/dL\n")

    seed(api, reports)
    ok = report_on(api, reports)

    print(f"\nSign in at the demo with {DEMO_EMAIL} / {DEMO_PASSWORD}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
