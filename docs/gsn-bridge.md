# GSN Bridge Retirement

The experimental `/api/gsn/prepare` endpoint and isolated `gsn-runtime` are removed
by this change. They added a separate Eve/Jev section-review hop for a consumer
Muse demo. Navoria already supports application updates through its native MCP
server, so this hop is unnecessary for that journey.

The GSN browser path uses the existing `AgentPortalAdapter` in
[the GSN SDK](https://github.com/navapbc/labs-gsn-benefits-gateway-sdk), wired in
[labs-gsn](https://github.com/navapbc/labs-gsn). The consumer Muse path calls
Navoria's existing `/mcp` tools directly. Neither path needs this Riverside bridge.
The ordinary Riverside Eve runtime, Jev integrations and browser tools remain.

## Retirement Order

1. Update the consumer Muse client to native Navoria `update_application`,
   `get_application_status` and other existing MCP tools. Verify preparation and
   read-back, then explicit fictional submission separately.
2. Review and deploy the Navoria correction that removes `gsn_prepare_section` and
   the bridge signing-key injection. Existing applications and OAuth grants stay.
3. Review and merge this cleanup to `develop`. Normal deployment removes the
   extra loopback runtime, route and public-key configuration.
4. Remove the unused `GSN_BRIDGE_PRIVATE_KEY` GitHub development secret from the
   Navoria repo and `GSN_BRIDGE_PUBLIC_KEY` variable from this repo after both
   deployments are verified. Do not read or copy the private key during cleanup.

Keep `lib/db/migrations/0012_gsn_bridge_requests.sql` and its journal entry:
that additive migration has already shipped. Removing a historical migration or
dropping its table would make existing and new databases diverge. No table drop,
application reset or data rollback is required. The retired request-ID rows hold
no applicant answers. Historical experiment commits remain available in PR 366.

This PR retires an unused integration; it does not replace the Riverside agent,
publish a GSN SDK release, or deploy changes to Riverside production.
