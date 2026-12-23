"""The notification layer must not reach the network.

CareAI runs a public demo seeded with synthetic patients, and the emergency
agent fires on any High-risk report. Every alert in that demo is addressed to
a phone number and an email address that belong to a synthetic patient - which
means they either do not exist, or they belong to a real stranger who never
asked to hear from a portfolio project.

So send_sms and send_email log and return. These tests hold that open by
taking the network away: sockets are replaced with something that raises, and
the functions still have to succeed. A future change that wires in Twilio or
SMTP without a settings gate fails here rather than in someone's inbox.

They are not a test of a feature. They are a test that a feature is absent.
"""
import http.client
import smtplib
import socket
import urllib.request

import pytest

from app.notifications.email_service import send_email
from app.notifications.sms_service import send_sms


@pytest.fixture
def no_network(monkeypatch):
    """Make the ways out of this process fail loudly.

    This blocks the egress APIs a real implementation would reach for - HTTP
    for Twilio or SendGrid, smtplib for SMTP, socket.create_connection
    underneath both - rather than socket.socket itself. Banning that outright
    is the stricter test and it does not work: asyncio opens a socket pair to
    wake its own event loop on Windows, so the ban fires in the test harness
    before the code under test is ever reached.
    """

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "the notification layer tried to reach the network")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(http.client.HTTPConnection, "request", forbidden)
    monkeypatch.setattr(http.client.HTTPSConnection, "request", forbidden)
    monkeypatch.setattr(smtplib, "SMTP", forbidden)
    monkeypatch.setattr(smtplib, "SMTP_SSL", forbidden)


class TestNotificationsStayOffTheNetwork:

    @pytest.mark.asyncio
    async def test_sms_sends_nothing_anywhere(self, no_network):
        assert await send_sms("+15555550123", "Creatinine is critically high.")

    @pytest.mark.asyncio
    async def test_email_sends_nothing_anywhere(self, no_network):
        assert await send_email(
            "nobody@example.invalid", "Urgent", "Creatinine is critically high.")

    @pytest.mark.asyncio
    async def test_sms_reports_success_so_the_agent_graph_continues(self):
        """A mocked send still has to look like a send.

        The emergency agent branches on this return value. If the mock
        returned False the graph would take its failure path in the demo, and
        the demo would show an escalation that failed - which is a bug nobody
        has, dressed up as one.
        """
        assert await send_sms("+15555550123", "x") is True
        assert await send_email("nobody@example.invalid", "x", "y") is True


class TestTheMockIsDeliberate:

    def test_no_sms_or_email_client_is_imported(self):
        """The giveaway that a live client has been wired in.

        Checking the module's source rather than its behaviour is unusual, but
        the thing being guarded is a line of code someone uncomments: the
        commented-out Twilio and smtplib examples in these files are an
        invitation, and this is the note pinned to it.
        """
        import app.notifications.email_service as email_module
        import app.notifications.sms_service as sms_module

        for module in (sms_module, email_module):
            imported = set(vars(module))
            for client in ("Client", "smtplib", "twilio", "sendgrid", "boto3"):
                assert client not in imported, (
                    f"{module.__name__} imports {client}: notifications can now "
                    "leave the machine. Gate it behind a setting that is off "
                    "for the demo before shipping this.")
