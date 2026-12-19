# MCP access (OAuth 2.1)

rag_project is the OAuth authorization server for the AnswerFlow MCP server. Code: `features/mcp-auth/`.

- Dynamic client registration, auth code + PKCE; the user signs in with their normal AnswerFlow login.
- Access tokens are rag_project JWTs. The MCP server sends them back as the `access_token` cookie, so `requireAuth` sees the real user (no shared service account).
- `POST /oauth/introspect` lets the MCP server validate tokens. It needs `Authorization: Bearer <INTROSPECTION_SECRET>`.

## Env

| Var | Purpose |
|-----|---------|
| `MCP_RESOURCE_URL` | MCP server URL tokens are issued for (default `http://localhost:8001/mcp`) |
| `MCP_AUTH_ISSUER` | rag_project's public URL |
| `FRONTEND_URL` | Where the login page lives |
| `INTROSPECTION_SECRET` | Shared with the MCP server |

## MCP servers

- `mcp-oauth/` — Python reference server (local).
- `mcp-worker/` — Cloudflare Workers port, the one to deploy. Steps in its README.

Tests: `node --test features/mcp-auth/mcp_auth.test.mjs`.
