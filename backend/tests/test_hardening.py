"""Tests for the production hardening: cookies, CORS and rate limiting.

Each of these guards something that fails *quietly* in a deployment and is
awkward to notice:

  * a Lax cookie is simply never sent to an API on another domain, so a
    perfectly healthy login leaves the user logged out;
  * `delete_cookie` with attributes that do not match the ones the cookie
    was set with does nothing, so logging out does not log you out;
  * `allow_origins=["*"]` with credentials is rejected by the browser
    rather than by the server, so the API looks fine and every
    authenticated call fails;
  * a per-IP limit behind a load balancer counts the whole world as one
    caller, and still looks like it works because it does fire.
"""
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.core.cookies import clear_auth_cookie, cookie_policy, set_auth_cookie
from app.core.rate_limit import caller_key, client_address


@pytest.fixture
def restore_settings():
    kept = {k: getattr(settings, k) for k in
            ("ENVIRONMENT", "COOKIE_SAMESITE", "TRUST_PROXY_HEADERS",
             "ALLOWED_ORIGINS")}
    yield
    for k, v in kept.items():
        setattr(settings, k, v)


def fake_request(headers=None, cookies=None, client_host="127.0.0.1"):
    request = MagicMock()
    request.headers = headers or {}
    request.cookies = cookies or {}
    request.client = MagicMock(host=client_host)
    return request


# ── the auth cookie ─────────────────────────────────────────────────────

class TestCookiePolicy:
    def test_development_uses_lax_and_no_secure(self, restore_settings):
        settings.ENVIRONMENT = "development"
        settings.COOKIE_SAMESITE = ""
        assert cookie_policy() == {"secure": False, "samesite": "lax"}

    def test_production_uses_none_and_secure(self, restore_settings):
        """Vercel and Cloud Run are different registrable domains, so a Lax
        cookie is never sent with an API call and login silently fails."""
        settings.ENVIRONMENT = "production"
        settings.COOKIE_SAMESITE = ""
        assert cookie_policy() == {"secure": True, "samesite": "none"}

    def test_samesite_none_always_implies_secure(self, restore_settings):
        """Browsers drop a SameSite=None cookie that is not Secure, so the
        pair must never be emitted apart - even in development."""
        settings.ENVIRONMENT = "development"
        settings.COOKIE_SAMESITE = "none"
        policy = cookie_policy()
        assert policy["samesite"] == "none"
        assert policy["secure"] is True

    def test_an_explicit_setting_overrides_the_environment(self, restore_settings):
        """For the case where both ends end up on one parent domain."""
        settings.ENVIRONMENT = "production"
        settings.COOKIE_SAMESITE = "lax"
        assert cookie_policy() == {"secure": True, "samesite": "lax"}

    def test_the_setting_is_case_and_space_insensitive(self, restore_settings):
        settings.ENVIRONMENT = "development"
        settings.COOKIE_SAMESITE = "  LAX  "
        assert cookie_policy()["samesite"] == "lax"


class TestSettingAndClearingAgree:
    """The bug this prevents: logout that does not log you out."""

    def _attrs(self, fn, *args):
        response = MagicMock()
        fn(response, *args)
        call = (response.set_cookie if fn is set_auth_cookie
                else response.delete_cookie)
        return call.call_args.kwargs

    @pytest.mark.parametrize("environment", ["development", "production"])
    def test_clearing_uses_the_same_attributes_as_setting(
            self, restore_settings, environment):
        settings.ENVIRONMENT = environment
        settings.COOKIE_SAMESITE = ""

        setting = self._attrs(set_auth_cookie, "a-token")
        clearing = self._attrs(clear_auth_cookie)

        for attribute in ("key", "path", "httponly", "secure", "samesite"):
            assert setting[attribute] == clearing[attribute], (
                f"{attribute} differs between set and delete, so the browser "
                f"keeps the cookie and logout does nothing")

    def test_the_cookie_is_http_only(self, restore_settings):
        settings.ENVIRONMENT = "production"
        assert self._attrs(set_auth_cookie, "a-token")["httponly"] is True

    def test_the_token_is_what_gets_stored(self, restore_settings):
        response = MagicMock()
        set_auth_cookie(response, "the-token")
        assert response.set_cookie.call_args.kwargs["value"] == "the-token"


# ── CORS ────────────────────────────────────────────────────────────────

class TestTheCorsGuard:
    """Exercised through `_checked_origins` rather than by reimporting
    app.main. Reimporting replaced the module-level `app` object that other
    tests had already taken a reference to, and six unrelated tests started
    failing - a test polluting global state is a worse problem than the one
    it was checking."""

    def _check(self, origins, environment="development"):
        from app.main import _checked_origins
        settings.ALLOWED_ORIGINS = origins
        settings.ENVIRONMENT = environment
        return _checked_origins()

    def test_a_wildcard_origin_is_refused(self, restore_settings):
        """Not a permissive setting - a broken one. The browser refuses
        `Access-Control-Allow-Origin: *` on a credentialed request, so every
        logged-in call fails while the server looks healthy."""
        with pytest.raises(RuntimeError) as err:
            self._check(["*"])
        assert "credential" in str(err.value).lower()

    def test_an_empty_origin_list_is_refused(self, restore_settings):
        with pytest.raises(RuntimeError) as err:
            self._check([])
        assert "empty" in str(err.value).lower()

    def test_a_list_of_blanks_counts_as_empty(self, restore_settings):
        with pytest.raises(RuntimeError):
            self._check(["", "   "])

    def test_a_wildcard_among_real_origins_is_still_refused(self, restore_settings):
        with pytest.raises(RuntimeError):
            self._check(["https://careai.vercel.app", "*"])

    def test_normal_origins_pass_through(self, restore_settings):
        assert self._check(["https://careai.vercel.app"]) == \
            ["https://careai.vercel.app"]

    def test_surrounding_whitespace_is_trimmed(self, restore_settings):
        assert self._check(["  https://careai.vercel.app  "]) == \
            ["https://careai.vercel.app"]

    def test_plain_http_in_production_warns_but_passes(self, restore_settings, caplog):
        """Legitimate on a private network, and impossible with a Secure
        cookie - so it is a log line, not a refusal."""
        with caplog.at_level("WARNING"):
            result = self._check(["http://internal.example"],
                                 environment="production")
        assert result == ["http://internal.example"]
        assert any("plain-HTTP" in r.message for r in caplog.records)

    def test_plain_http_in_development_is_silent(self, restore_settings, caplog):
        with caplog.at_level("WARNING"):
            self._check(["http://localhost:3000"])
        assert not [r for r in caplog.records if "plain-HTTP" in r.message]


# ── who the limiter thinks you are ──────────────────────────────────────

class TestTheClientAddress:
    def test_the_socket_address_is_used_by_default(self, restore_settings):
        settings.TRUST_PROXY_HEADERS = False
        request = fake_request(headers={"x-forwarded-for": "9.9.9.9"},
                               client_host="10.0.0.1")
        assert client_address(request) == "10.0.0.1", (
            "trusting X-Forwarded-For with no proxy lets any caller claim "
            "any IP and walk past every limit")

    def test_the_forwarded_header_is_used_behind_a_trusted_proxy(
            self, restore_settings):
        settings.TRUST_PROXY_HEADERS = True
        request = fake_request(headers={"x-forwarded-for": "9.9.9.9"},
                               client_host="10.0.0.1")
        assert client_address(request) == "9.9.9.9"

    def test_the_leftmost_entry_is_the_client(self, restore_settings):
        """Cloud Run and Render prepend the real client and append their
        own hops, so the first entry is the caller."""
        settings.TRUST_PROXY_HEADERS = True
        request = fake_request(
            headers={"x-forwarded-for": "9.9.9.9, 10.0.0.5, 10.0.0.6"})
        assert client_address(request) == "9.9.9.9"

    @pytest.mark.parametrize("header", ["", "   ", ", , "])
    def test_a_useless_header_falls_back_to_the_socket(
            self, restore_settings, header):
        settings.TRUST_PROXY_HEADERS = True
        request = fake_request(headers={"x-forwarded-for": header},
                               client_host="10.0.0.1")
        assert client_address(request) == "10.0.0.1"


class TestTheCallerKey:
    def test_an_authenticated_caller_is_keyed_on_the_user(self):
        from app.core.security import create_access_token
        token = create_access_token(subject="user-123")
        assert caller_key(fake_request(cookies={"careai_token": token})) == \
            "user:user-123"

    def test_an_anonymous_caller_is_keyed_on_the_address(self, restore_settings):
        settings.TRUST_PROXY_HEADERS = False
        assert caller_key(fake_request(client_host="10.0.0.1")) == "ip:10.0.0.1"

    def test_an_unreadable_token_falls_back_rather_than_raising(
            self, restore_settings):
        settings.TRUST_PROXY_HEADERS = False
        key = caller_key(fake_request(cookies={"careai_token": "not-a-jwt"},
                                      client_host="10.0.0.1"))
        assert key == "ip:10.0.0.1"

    def test_two_users_do_not_share_a_budget(self):
        from app.core.security import create_access_token
        a = caller_key(fake_request(
            cookies={"careai_token": create_access_token(subject="a")}))
        b = caller_key(fake_request(
            cookies={"careai_token": create_access_token(subject="b")}))
        assert a != b, "one user could otherwise spend another's quota"

    def test_an_expired_token_still_keys_on_its_user(self):
        """Expiry is authentication's job. For limiting, a stable key per
        caller is what matters, and rejecting the key would push an expired
        session onto the shared IP bucket."""
        from datetime import timedelta
        from app.core.security import create_access_token
        token = create_access_token(subject="user-123",
                                    expires_delta=timedelta(seconds=-60))
        assert caller_key(fake_request(cookies={"careai_token": token})) == \
            "user:user-123"


# ── the limits actually firing ──────────────────────────────────────────

@pytest.mark.asyncio
class TestTheLimitsFire:
    async def _login_repeatedly(self, client, times, headers=None):
        codes = []
        for _ in range(times):
            response = await client.post(
                "/api/v1/auth/login",
                data={"username": "a@b.c", "password": "x"},
                headers=headers or {})
            codes.append(response.status_code)
        return codes

    @pytest.fixture
    def client_with_failing_login(self):
        from app.main import app
        from app.db.session import get_db

        class Result:
            def scalars(self): return self
            def first(self): return None

        class Db:
            async def execute(self, *a, **k): return Result()

        app.dependency_overrides[get_db] = lambda: Db()
        yield AsyncClient(transport=ASGITransport(app=app),
                          base_url="http://test")
        app.dependency_overrides.clear()

    async def test_login_is_limited(self, client_with_failing_login):
        async with client_with_failing_login as client:
            limit = int(settings.RATE_LIMIT_LOGIN.split("/")[0])
            codes = await self._login_repeatedly(client, limit + 2)

        assert codes[:limit] == [401] * limit, "the limit fired too early"
        assert codes[limit] == 429, "the limit never fired"

    async def test_a_limited_response_says_when_to_retry(
            self, client_with_failing_login):
        async with client_with_failing_login as client:
            limit = int(settings.RATE_LIMIT_LOGIN.split("/")[0])
            await self._login_repeatedly(client, limit)
            response = await client.post(
                "/api/v1/auth/login",
                data={"username": "a@b.c", "password": "x"})

        assert response.status_code == 429
        assert response.headers.get("retry-after") == "60"
        assert "try again" in response.json()["detail"].lower()

    async def test_one_callers_limit_does_not_block_another(
            self, client_with_failing_login, restore_settings):
        """The whole point of keying per caller. Behind a proxy this is also
        the difference between limiting an abuser and limiting everyone."""
        settings.TRUST_PROXY_HEADERS = True
        limit = int(settings.RATE_LIMIT_LOGIN.split("/")[0])

        async with client_with_failing_login as client:
            exhausted = await self._login_repeatedly(
                client, limit + 1, headers={"x-forwarded-for": "1.1.1.1"})
            innocent = await self._login_repeatedly(
                client, 1, headers={"x-forwarded-for": "2.2.2.2"})

        assert exhausted[-1] == 429
        assert innocent == [401], "a second caller was punished for the first"

    async def test_the_limiter_can_be_turned_off(self, client_with_failing_login):
        """RATE_LIMIT_ENABLED exists so a deployment can disable limits
        without editing decorators."""
        from app.core.rate_limit import limiter
        limiter.enabled = False
        try:
            async with client_with_failing_login as client:
                codes = await self._login_repeatedly(
                    client, int(settings.RATE_LIMIT_LOGIN.split("/")[0]) + 3)
            assert 429 not in codes
        finally:
            limiter.enabled = True


class TestTheLimitsAreConfigured:
    @pytest.mark.parametrize("name", [
        "RATE_LIMIT_LOGIN", "RATE_LIMIT_REGISTER",
        "RATE_LIMIT_UPLOAD", "RATE_LIMIT_LLM"])
    def test_each_limit_parses(self, name):
        from limits import parse
        assert parse(getattr(settings, name)) is not None

    def test_every_llm_endpoint_is_limited(self):
        """A new LLM route added without a limit is a cost leak, so this
        counts them rather than trusting the decorators were remembered."""
        import re
        from pathlib import Path
        source = Path(__file__).resolve().parents[1] / "app/api/endpoints/ai.py"
        text = source.read_text(encoding="utf-8")

        routes = re.findall(r'^@router\.(?:post|get)\(', text, re.M)
        limits = re.findall(r'^@limiter\.limit\(settings\.RATE_LIMIT_LLM\)',
                            text, re.M)
        assert len(routes) == len(limits), (
            f"{len(routes)} routes but {len(limits)} limits in ai.py")

    def test_upload_is_limited(self):
        from pathlib import Path
        source = Path(__file__).resolve().parents[1] / "app/api/endpoints/reports.py"
        assert "RATE_LIMIT_UPLOAD" in source.read_text(encoding="utf-8")
