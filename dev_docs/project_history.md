# rag_project: recent work and context

This is a handover note covering the MCP / Ask AI work, the deploy fixes and the restructure, plus what is still open. Architecture basics are in `CLAUDE.md`; the OAuth details are in `dev_docs/mcp_oauth.md`.

Last updated: 2026-12-20.

## Where things run

| Piece | Host | Repo | Deploys on |
|---|---|---|---|
| Backend (this repo) | Render free tier, Docker, `https://answerflowai.onrender.com` | `Rocky4554/Rag_Project-` | push to `main` |
| Frontend | Vercel, `https://www.answerflowai.in` | `Rocky4554/rag_frontend` | push to `main` |
| MCP server + Ask AI agent | Cloudflare Worker, `https://mcp.answerflowai.in` | `Rocky4554/answerflow-mcp` | push to `main` |
| Python MCP server (reference, local only) | none | `Rocky4554/mcp_server` | none |

The old EC2 GitHub Action is **disabled** on GitHub but the file still exists. Deleting it needs `gh auth refresh -h github.com -s workflow` first.

## What was done, in order

### 1. OAuth 2.1 server for MCP (`features/mcp-auth/`)
- This backend is the authorization server: dynamic client registration, auth code with PKCE, and login through the normal AnswerFlow account.
- Tokens are our own JWTs. The Worker sends them back as the `access_token` cookie, so `requireAuth` sees the real user.
- `POST /oauth/introspect` lets the Worker check tokens. It requires `Authorization: Bearer <INTROSPECTION_SECRET>`.
- The login and consent page is in the frontend at `/mcp/authorize`.

### 2. Production env on Render (done)
| Var | Value |
|---|---|
| `MCP_AUTH_ISSUER` | `https://answerflowai.onrender.com` |
| `MCP_RESOURCE_URL` | `https://mcp.answerflowai.in/mcp` |
| `FRONTEND_URL` | `https://www.answerflowai.in` |
| `INTROSPECTION_SECRET` | shared with the Cloudflare Worker; stored in both dashboards, not in git |

Check after a deploy: `/.well-known/oauth-authorization-server` must show the onrender.com issuer, not `localhost:5000`.

### 3. Render startup fix (`b8217e8`)
The server never opened its port when the LangGraph PostgresSaver setup hung on Supabase Postgres. Now the setup is capped at 20 seconds and the server runs without a checkpointer (`checkpointer === null` means "none"). Log lines to look for: `Interview agent ready (PostgresSaver)` or `PostgresSaver failed, using no checkpointer`.

### 4. Smaller install (`120efda`)
The production install went from 525 MB to 330 MB (unused dependencies removed, Docker image trimmed), so Render free builds are faster. Cold start after 15 minutes idle is still about 50 seconds; only a keep-alive ping (for example UptimeRobot on `/ping`) avoids it, and that uses most of the 750 free hours.

### 5. Restructure by feature (`e86e3f1`)
56 files moved with `git mv` into `core/`, `agents/`, `features/<name>/`. The layout and the "add a feature or agent" rules are in `CLAUDE.md`. Heavy SDKs load lazily with `await import()` to keep boot fast.

### 6. Ask AI agent support (branch `ask-agent`, not pushed)
- `POST /oauth/agent-token` (`c15b454`): the website swaps its login cookie for a 15-minute token scoped to `AGENT_RESOURCE_URL` (`https://mcp.answerflowai.in/agent`).
- `19df8cc`:
  - Only a real web session can mint agent tokens; MCP and agent tokens can't.
  - `/oauth/introspect` no longer uses the shared auth rate limit.
- The agent itself runs in the Cloudflare Worker. See `mcp-worker/docs/project_history.md` for the sandbox, the 3 modes (classic, typed-API code mode, search + execute) and the test results.

## Endpoints the agent and MCP tools call
`GET /api/auth/profile`, `GET /api/history/activity`, `GET /api/history/documents`, `POST /api/upload/text`, `DELETE /api/history/documents/:sessionId`, `POST /api/chat`, `GET /api/chat/history/:sessionId`, `POST /api/summary`, `POST /api/quiz`, `GET /api/history/quizzes`, `GET /api/history/interviews`.

If any of these change shape, update the matching tool in `mcp-worker/src/tools/` and run `npm run gen` there.

## Open items

1. **Push and merge `ask-agent`** in all three repos, in this order: backend, then Worker, then frontend. Before merging, set `AGENT_RESOURCE_URL=https://mcp.answerflowai.in/agent` on Render.
2. **`core/llm.js` still uses Groq `llama-3.3-70b-versatile`, which Groq retired.** Production calls probably fall through to OpenRouter. Switch to a live model (for example `openai/gpt-oss-120b`) and update the LLM fallback chain section in `CLAUDE.md`.
3. **`env_example.md` holds real live keys.** It is gitignored. Move them into `.env` and delete the file.
4. Voice interview not re-tested by hand since the restructure.
5. Older commits in some repos still carry the Mac's default author email. Commits since the change use Rocky's no-reply address.
