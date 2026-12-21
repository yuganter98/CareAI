"""
What `complete()` says when a reply arrives at the token limit.

These exist because of a failure that took a live deployment to find. The
configured model was a reasoning model: it spent the entire budget in the
reasoning channel and returned `content=""`. Every caller parses JSON out of
`content`, so all of them fell back - the report analysis came back as
"Automated analysis could not be completed", risk level "Unknown", with
nothing in the log naming a cause. The warning that did fire said the reply
was "truncated" and to raise LLM_MAX_TOKENS, which described neither what
happened nor the fix: the tokens were spent, not cut off, and the model
needed replacing rather than a larger budget.

So the contract under test is what the operator can learn from one log line:
whether any content came back, and where the tokens went.
"""
import logging

import pytest
from unittest.mock import AsyncMock, patch

from app.agents import llm_client


def _reply(content, finish_reason="length", reasoning_tokens=0,
           completion_tokens=1500):
    """A response shaped like the fields `complete()` actually reads."""
    class Details:
        pass

    class Usage:
        pass

    class Message:
        pass

    class Choice:
        pass

    class Response:
        pass

    details = Details()
    details.reasoning_tokens = reasoning_tokens
    usage = Usage()
    usage.completion_tokens_details = details
    usage.completion_tokens = completion_tokens
    message = Message()
    message.content = content
    choice = Choice()
    choice.message = message
    choice.finish_reason = finish_reason
    response = Response()
    response.choices = [choice]
    response.usage = usage
    return response


async def _call(reply, caplog, level=logging.WARNING):
    with patch.object(llm_client, "llm") as fake_llm:
        fake_llm.chat.completions.create = AsyncMock(return_value=reply)
        with caplog.at_level(level, logger=llm_client.logger.name):
            returned = await llm_client.complete(
                model="m", messages=[{"role": "user", "content": "hi"}])
    return returned


class TestTruncationLogging:

    async def test_an_empty_reply_at_the_limit_is_an_error_not_a_warning(
            self, caplog):
        """
        Empty content is not a truncated answer, it is no answer: the caller
        has nothing to parse and *will* fall back. Logging it at warning
        alongside ordinary truncation is what let this hide - the deployment
        host's log filter for errors showed nothing at all.
        """
        await _call(_reply("", reasoning_tokens=1500), caplog)

        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert errors, "an empty reply at the limit must be logged as an error"
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    async def test_the_log_says_where_the_tokens_went(self, caplog):
        """
        The number that identifies this failure is the reasoning count. Without
        it the line cannot be told apart from a genuinely long answer, which
        is the difference between raising the budget and changing the model.
        """
        await _call(_reply("", reasoning_tokens=1500), caplog)

        message = caplog.records[0].getMessage()
        assert "1500 reasoning tokens" in message
        assert "0 content chars" in message
        assert "reasoning" in message.lower()

    async def test_a_truncated_answer_stays_a_warning(self, caplog):
        """
        Content that ran out of room is the original case and still points at
        LLM_MAX_TOKENS. It must not be promoted to an error, or the error
        level stops meaning "this reply is unusable".
        """
        await _call(_reply('{"summary": "partial', reasoning_tokens=0), caplog)

        assert [r for r in caplog.records if r.levelno == logging.WARNING]
        assert not [r for r in caplog.records if r.levelno == logging.ERROR]
        assert "LLM_MAX_TOKENS" in caplog.records[0].getMessage()

    async def test_a_complete_reply_logs_nothing(self, caplog):
        """A reply that finished normally is not an event."""
        await _call(_reply('{"summary": "all fine"}', finish_reason="stop"),
                    caplog, level=logging.DEBUG)

        assert not [r for r in caplog.records
                    if r.levelno >= logging.WARNING]

    async def test_usage_without_reasoning_details_does_not_raise(
            self, caplog):
        """
        Not every provider returns completion_tokens_details. The logging is
        diagnostics: it must never be the reason a request fails.
        """
        reply = _reply("", reasoning_tokens=0)
        reply.usage.completion_tokens_details = None

        returned = await _call(reply, caplog)

        assert returned is reply
        assert "0 reasoning tokens" in caplog.records[0].getMessage()

    async def test_the_configured_default_is_used_when_absent(self):
        """
        The bound exists so a provider cannot price a request at the model's
        whole output window. A caller that passes no max_tokens still gets it.
        """
        reply = _reply("ok", finish_reason="stop")
        with patch.object(llm_client, "llm") as fake_llm:
            create = AsyncMock(return_value=reply)
            fake_llm.chat.completions.create = create
            await llm_client.complete(
                model="m", messages=[{"role": "user", "content": "hi"}])

        assert create.await_args.kwargs["max_tokens"] == \
            llm_client.settings.LLM_MAX_TOKENS

    async def test_an_explicit_max_tokens_is_not_overridden(self):
        """A caller that knows its own budget keeps it."""
        reply = _reply("ok", finish_reason="stop")
        with patch.object(llm_client, "llm") as fake_llm:
            create = AsyncMock(return_value=reply)
            fake_llm.chat.completions.create = create
            await llm_client.complete(
                model="m", messages=[{"role": "user", "content": "hi"}],
                max_tokens=42)

        assert create.await_args.kwargs["max_tokens"] == 42


class TestDisableReasoning:
    """
    LLM_DISABLE_REASONING carries OpenRouter's `reasoning` field, which turns
    a reasoning model into one this app can use: on the same model and report,
    27.5s with an empty reply became 1.7s with valid JSON.

    It is off by default because the field is an extension to the OpenAI
    schema and a provider that does not know it may reject the request.
    """

    async def _sent(self, **overrides):
        reply = _reply("ok", finish_reason="stop")
        with patch.object(llm_client, "llm") as fake_llm:
            create = AsyncMock(return_value=reply)
            fake_llm.chat.completions.create = create
            await llm_client.complete(
                model="m", messages=[{"role": "user", "content": "hi"}],
                **overrides)
        return create.await_args.kwargs

    async def test_off_by_default_sends_nothing_extra(self, monkeypatch):
        """
        The default must stay inert: an endpoint that rejects unknown body
        fields has to keep working for anyone who has not opted in.
        """
        monkeypatch.setattr(llm_client.settings, "LLM_DISABLE_REASONING",
                            False)

        assert "extra_body" not in await self._sent()

    async def test_on_sends_reasoning_disabled(self, monkeypatch):
        monkeypatch.setattr(llm_client.settings, "LLM_DISABLE_REASONING",
                            True)

        sent = await self._sent()

        assert sent["extra_body"]["reasoning"] == {"enabled": False}

    async def test_a_callers_own_extra_body_survives(self, monkeypatch):
        """
        Assigning extra_body instead of merging would silently drop whatever
        a caller had put there - the kind of loss that shows up far from here.
        """
        monkeypatch.setattr(llm_client.settings, "LLM_DISABLE_REASONING",
                            True)

        sent = await self._sent(extra_body={"provider": {"sort": "latency"}})

        assert sent["extra_body"]["provider"] == {"sort": "latency"}
        assert sent["extra_body"]["reasoning"] == {"enabled": False}

    async def test_a_caller_that_sets_reasoning_itself_wins(self,
                                                            monkeypatch):
        """
        setdefault, not assignment: a caller asking for a specific reasoning
        budget means it, and the global switch must not overrule it.
        """
        monkeypatch.setattr(llm_client.settings, "LLM_DISABLE_REASONING",
                            True)

        sent = await self._sent(
            extra_body={"reasoning": {"max_tokens": 200}})

        assert sent["extra_body"]["reasoning"] == {"max_tokens": 200}
