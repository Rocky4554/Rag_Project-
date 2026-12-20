# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RAG-powered AI Voice Interview Platform. Users upload PDFs, the system builds a vector store, then conducts adaptive voice interviews over WebRTC using a LangGraph state machine.

Recent work (MCP OAuth, Render fixes, restructure, Ask AI) and open items: `dev_docs/project_history.md`.

## Commands

```bash
npm start                                          # Express + Socket.io on $PORT (Render sets it)
npm run dev                                        # same, with nodemon
node --test features/mcp-auth/mcp_auth.test.mjs   # MCP OAuth tests
```

No build or lint step. Deployed on Render from the Dockerfile; every push to main redeploys.

## Project Structure

Code is grouped by feature. A feature folder holds its routes and its own logic; shared pieces live in `core/` (app plumbing) or `agents/` (agent building blocks).

```
server.js                 # app setup, Socket.io, mounts every feature's router
core/                     # shared app plumbing, no feature logic
  db.js supabase.js       # Supabase client + DB helpers
  llm.js embeddings.js    # LLM fallback chain, embeddings
  logger.js env.js jwt.js email.js validation.js sessionRestore.js authenticateUser.js
  middleware/auth.js      # requireAuth / optionalAuth
  tts/                    # text-to-speech provider registry (polly, kokoro, gemini)
agents/                   # building blocks for any agent
  tools/                  # ONE tool registry + adapters (gemini, langchain, livekit)
  shared/                 # voice pipeline: LiveKit worker base, Deepgram STT, PCM TTS, audio publisher
features/
  auth/                   # signup, login, refresh, profile
  mcp-auth/               # OAuth 2.1 server for the MCP server (see dev_docs/mcp_oauth.md)
  documents/              # upload + session routes, pipeline/ (pdf, chunking, Qdrant, BM25, hybrid retrieval, RAG)
  chat/ quiz/ summary/ history/
  interview/              # routes, LangGraph agents (classic + deep), voice/ (LiveKit interview worker)
  voice/                  # conversational voice AI (Gemini Live) + LiveKit/Deepgram token routes
scripts/  public/  assets/tts/  supabase/  dev_docs/
```

### Adding a feature or an agent

1. Create `features/<name>/` with `<name>.routes.js` exporting `create<Name>Routes(deps)` (returns an Express Router), and mount it in `server.js`.
2. Give an agent tools by registering them once in `agents/tools/registry.js`; the adapters expose them to Gemini, LangChain and LiveKit.
3. Load heavy SDKs inside the handler with `await import(...)`, not at the top of the file, so server boot stays fast on Render free.
4. Long-running or heavy agents (e.g. `agents/shared/livekitAgentSession.js`, which needs `@livekit/agents`) belong in a separate Render worker, not in `server.js`.

## Architecture

### Core Pipeline

```
PDF Upload → text extraction (pdf-parse) → chunking (900 chars, 150 overlap)
  → deduplicate → embed (Gemini gemini-embedding-001, batched/cached)
  → store in Qdrant (per-session collections)
```

### LLM Fallback Chain

Groq (llama-3.3-70b) → OpenRouter (llama-3.3-70b) → Gemini (gemini-2.5-flash). Factory in `lib/llm.js`.

### LangGraph Interview State Machine (`features/interview/interviewAgent.js`)

8-node graph: `planCurriculum → processAnswer → handleEdgeCase → prefetchContext + adaptDifficulty (parallel) → updateSummary → generateQuestion → generateFinalReport`. State has ~20 channels tracking curriculum, scores, difficulty, follow-ups, and struggle streaks.

### Real-Time Voice Path

```
Browser mic → LiveKit WebRTC → features/interview/voice/worker.js (InterviewAgentWorker)
  → agents/shared/stt.js (Deepgram nova-3 via WebSocket) → transcript
  → features/interview/voice/sessionBridge.js → LangGraph state machine
  → LLM generates response → agents/shared/tts.js (PCM)
  → agents/shared/audioPublisher.js (10ms PCM chunks) → LiveKit → browser audio
```

### Key Modules

- **`server.js`** — Express app setup, Socket.io events, mounts feature routers. `startServer()` sets up the PostgresSaver checkpointer (capped at 20s, then runs without one) before listening. Holds in-memory `sessionCache` (vectorStore, docs) with persistent data in Supabase.
- **`features/*/*.routes.js`** — Each exports a factory receiving shared deps (sessionCache, io, etc.) and returning an Express Router.
- **`features/documents/pipeline/rag.js`** — RAG query: prepends last 3 chat pairs, retrieves top 3 chunks from Qdrant, invokes LLM.
- **`features/documents/pipeline/vectorStore.js`** — Qdrant integration with SHA256-based embedding cache (`.cache/embedding-cache.json`). Batches of 20, 250ms inter-batch delay, 3 retries with backoff.
- **`core/tts/index.js`** — Provider registry. `TTS_PROVIDER` selects the provider. App code imports from `core/tts/speechToAudio.js`.

### Persistence Layer

- **Supabase PostgreSQL** — users (auth), documents, chat_messages, interview_results, quiz_results, activities
- **LangGraph PostgresSaver** — interview agent checkpoints (auto-managed tables in same Supabase DB)
- **Qdrant** — vector embeddings only
- **LangSmith** — traces all LangGraph invocations with thread_id for observability

### API Endpoints

**Auth:**
- `POST /api/auth/signup` — Create account (email + password)
- `POST /api/auth/login` — Login, returns JWT session
- `POST /api/auth/refresh` — Refresh JWT token
- `GET /api/auth/profile` — User profile + documents + recent activity (auth required)

**Core:**
- `POST /api/upload` — Upload & process PDF, returns sessionId
- `POST /api/chat` — RAG query with chat history
- `GET /api/chat/history/:sessionId` — Retrieve persisted chat history (auth required)
- `POST /api/quiz` — Generate quiz from document
- `POST /api/summary` — Summarize document + generate audio
- `POST /api/interview/start` — Initialize LangGraph interview
- `POST /api/livekit/token` — WebRTC access token
- `GET /api/deepgram/token` — STT config for client

**History (auth required):**
- `GET /api/history/documents` — All user's uploaded documents
- `GET /api/history/interviews` — Interview results (optional ?documentId filter)
- `GET /api/history/quizzes` — Quiz results (optional ?documentId filter)
- `GET /api/history/activity` — User activity log

### Socket.io Events

- `register_session` — Client subscribes to session updates
- `transcript_final` / `ai_feedback` / `interview_done` — Server pushes interview state to UI

### Frontend (`public/index.html`)

Single-file app with tabbed UI: Upload, Config, Summary, Chat, Interview (setup/active/report), Quiz, Results. Uses Socket.io client and LiveKit browser SDK (`livekit-client.umd.min.js`).

## Environment Variables

See `.env.example`. Required keys: `GEMINI_API_KEY`, `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `LIVEKIT_URL`, `DEEPGRAM_API_KEY`, AWS credentials for Polly TTS, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_DB_URL`. Optional: `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` for LangSmith.
