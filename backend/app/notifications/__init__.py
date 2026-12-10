"""Outbound patient notifications.

DELIVERY_MODE is the one place that records whether anything actually leaves
this process. Both services below are stubs today: `send_sms` and
`send_email` log the message and return True, which is convenient for
development and indistinguishable from success to every caller.

That matters beyond development, because an alert row saying "sent" would be
a false record of having warned a patient. `app/db/models.py::Alert` stores
this value so the claim stays accurate, and the MCP server surfaces it so a
client cannot tell someone they were contacted when they were not.

Change this to "live" in the same commit that gives the services real
credentials - not before, and not separately.
"""

DELIVERY_MODE = "mock"
