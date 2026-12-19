import express from 'express';
import cors from 'cors';
import helmet from 'helmet';
import cookieParser from 'cookie-parser';
import rateLimit from 'express-rate-limit';
import multer from 'multer';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer } from 'http';
import { Server as SocketIOServer } from 'socket.io';

import { validateEnv, printEnvStatus } from './core/env.js';
import { serverLog, httpLogger } from './core/logger.js';
import { registerSocket, unregisterSocket, createInterviewAgent, clearSessionInterviewState } from "./features/interview/interviewAgent.js";
import { createDeepInterviewAgent } from "./features/interview/deepInterviewAgent.js";
import { createUploadRoutes } from './features/documents/upload.routes.js';
import { createChatRoutes } from './features/chat/chat.routes.js';
import { createQuizRoutes } from './features/quiz/quiz.routes.js';
import { createSummaryRoutes } from './features/summary/summary.routes.js';
import { createTokenRoutes } from './features/voice/tokens.routes.js';
import { createInterviewRoutes } from './features/interview/interview.routes.js';
import { createAuthRoutes } from './features/auth/auth.routes.js';
import { createMcpAuthRoutes } from './features/mcp-auth/index.js';
import { createHistoryRoutes } from './features/history/history.routes.js';
import { createSessionRoutes } from './features/documents/session.routes.js';
import { createConversationalAiRoutes } from './features/voice/voice.routes.js';
import { cleanupOldBM25Files } from './features/documents/pipeline/bm25Index.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ── Validate environment before anything else ────────────────────
validateEnv();
printEnvStatus();

// ── App setup ─────────────────────────────────────────────────────
const app = express();
const httpServer = createServer(app);
const PORT = process.env.PORT || 3000;

const allowedOrigins = process.env.CORS_ORIGINS
    ? process.env.CORS_ORIGINS.split(',').map(s => s.trim())
    : [`http://localhost:${PORT}`];

const io = new SocketIOServer(httpServer, {
    cors: { origin: allowedOrigins, methods: ["GET", "POST"], credentials: true }
});

// ── Shared state ─────────────────────────────────────────────────
const sessionCache = {};
const activeAgents = new Map();
const activeConversationalAgents = new Map();
const clientReadyResolvers = new Map();

// ── Session TTL cleanup (prevents memory leak) ──────────────────
const SESSION_TTL = parseInt(process.env.SESSION_TTL_MS) || 2 * 60 * 60 * 1000; // 2 hours default

setInterval(() => {
    // Wrapped: an throw here is an uncaught exception in a timer callback,
    // which takes the whole process down.
    try {
        const now = Date.now();
        let cleaned = 0;
        for (const [id, session] of Object.entries(sessionCache)) {
            if (now - (session.createdAt || 0) > SESSION_TTL) {
                // Stop active agents if running
                if (activeAgents.has(id)) {
                    activeAgents.get(id).stop();
                    activeAgents.delete(id);
                }
                if (activeConversationalAgents.has(id)) {
                    activeConversationalAgents.get(id).stop();
                    activeConversationalAgents.delete(id);
                }
                delete sessionCache[id];
                clearSessionInterviewState(id);
                cleaned++;
            }
        }
        if (cleaned > 0) {
            serverLog.info({ cleaned, remaining: Object.keys(sessionCache).length }, 'Session cleanup');
        }
    } catch (err) {
        serverLog.error({ err: err.message }, 'Session cleanup failed');
    }
}, 10 * 60 * 1000); // check every 10 minutes

// ── BM25 disk cache cleanup ───────────────────────────────────────
cleanupOldBM25Files(7).catch(() => {}); // run once at startup
setInterval(() => cleanupOldBM25Files(7).catch(() => {}), 24 * 60 * 60 * 1000); // repeat daily

// ── Socket.io ────────────────────────────────────────────────────
io.on('connection', (socket) => {
    serverLog.debug({ socketId: socket.id }, 'Client connected');

    socket.on('register_session', (sessionId) => {
        if (sessionId && typeof sessionId === 'string') {
            socket.join(sessionId);
            socket.data.sessionId = sessionId;
            registerSocket(sessionId, socket);
            serverLog.debug({ socketId: socket.id, sessionId }, 'Session registered');
        }
    });

    socket.on('client_audio_ready', (sessionId) => {
        serverLog.debug({ sessionId }, 'Client audio ready');
        const resolve = clientReadyResolvers.get(sessionId);
        if (resolve) {
            clientReadyResolvers.delete(sessionId);
            resolve();
        }
    });

    socket.on('disconnect', () => { 
        if (socket.data.sessionId) {
            unregisterSocket(socket.data.sessionId);
        }
        serverLog.debug({ socketId: socket.id }, 'Client disconnected');
    });
});

// ── Security middleware ──────────────────────────────────────────
// Trust Railway's proxy so rate-limiter uses real client IP (X-Forwarded-For)
app.set('trust proxy', 1);
app.use(helmet({
    contentSecurityPolicy: false, // allow inline scripts in public/index.html
    crossOriginEmbedderPolicy: false
}));
app.use(cors({ origin: allowedOrigins, methods: ['GET', 'POST', 'DELETE'], credentials: true }));
app.use(cookieParser());
app.use(express.json({ limit: '5mb' }));
app.use(httpLogger);
app.use(express.static(path.join(__dirname, 'public'), {
    setHeaders: (res, filePath) => {
        // index.html is a single-file app whose JS talks to this server's API
        // contract. A deploy that changes that contract (e.g. a form field
        // name) paired with a cached stale page is a silent, hard-to-diagnose
        // failure — force every navigation to fetch the current version.
        if (filePath.endsWith('.html')) {
            res.setHeader('Cache-Control', 'no-store');
        }
    },
}));

// ── Health check (before all route handlers) ────────────────────
app.get('/ping', (req, res) => {
    res.json({ status: 'ok', message: 'pong', timestamp: new Date().toISOString() });
});

// ── Rate limiters ────────────────────────────────────────────────
const apiLimiter = rateLimit({
    windowMs: 1 * 60 * 1000, // 1 minute
    max: 60,
    standardHeaders: true,
    legacyHeaders: false,
    message: { error: 'Too many requests, please try again later' }
});

const authLimiter = rateLimit({
    windowMs: 15 * 60 * 1000, // 15 minutes
    max: 100,
    message: { error: 'Too many auth attempts, please try again later' }
});

const llmLimiter = rateLimit({
    windowMs: 1 * 60 * 1000, // 1 minute
    max: 20,
    message: { error: 'Too many AI requests, please slow down' }
});

const uploadLimiter = rateLimit({
    windowMs: 5 * 60 * 1000, // 5 minutes
    max: 10,
    message: { error: 'Too many uploads, please try again later' }
});

// ── Multer (memory storage — no files written to disk) ──────────
const ALLOWED_MIMES = new Set([
    'application/pdf',
    'image/png', 'image/jpeg', 'image/jpg', 'image/webp', 'image/gif',
]);
const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: 20 * 1024 * 1024 }, // 20MB max
    fileFilter: (req, file, cb) => {
        if (ALLOWED_MIMES.has(file.mimetype)) cb(null, true);
        else cb(new Error('Unsupported file type. Allowed: PDF, PNG, JPG, WebP, GIF'), false);
    }
});

// ── Global error handler ─────────────────────────────────────────
function errorHandler(err, req, res, _next) {
    // Multer's "Unexpected field" only ever means the multipart field name the
    // client sent doesn't match what the route's upload.single(...)/array(...)
    // expects. err.field carries the exact name that was rejected — log it so
    // a mismatch is provable from the field name itself instead of guessed at.
    if (err.name === 'MulterError') {
        serverLog.error({ code: err.code, field: err.field, path: req.path }, 'Multer upload rejected');
        return res.status(400).json({
            error: err.code === 'LIMIT_UNEXPECTED_FILE'
                ? `Unexpected upload field "${err.field}" — please refresh the page and try again.`
                : err.message,
        });
    }

    serverLog.error({ err: err.message, path: req.path }, 'Unhandled error');
    const status = err.status || 500;
    res.status(status).json({
        error: process.env.NODE_ENV === 'production' ? 'Internal server error' : err.message
    });
}

// ── Initialize & Start ──────────────────────────────────────────
async function startServer() {
    // Initialize the interview agent with PostgresSaver (async)
    // INTERVIEW_AGENT_MODE=deep → intelligent orchestrator agent; else classic.
    const useDeepAgent = process.env.INTERVIEW_AGENT_MODE === 'deep';
    const agentFactory = useDeepAgent ? createDeepInterviewAgent : createInterviewAgent;
    serverLog.info({ mode: useDeepAgent ? 'deep' : 'classic' }, 'Initializing interview agent...');
    let interviewAgent;
    try {
        // A hung Postgres connect must not stop listen(): Render kills a deploy that opens no port.
        const timeout = new Promise((_, reject) =>
            setTimeout(() => reject(new Error('PostgresSaver setup timed out after 20s')), 20000).unref());
        interviewAgent = await Promise.race([agentFactory(), timeout]);
        serverLog.info({ mode: useDeepAgent ? 'deep' : 'classic' }, 'Interview agent ready (PostgresSaver)');
    } catch (err) {
        serverLog.warn({ err: err.message }, 'PostgresSaver failed, using no checkpointer');
        interviewAgent = await agentFactory(null);
    }

    // ── Routes with rate limiters ────────────────────────────────
    const deps = { sessionCache, activeAgents, activeVoiceAgents: activeConversationalAgents, clientReadyResolvers, io, upload, interviewAgent };

    // Introspection is secret-protected and every MCP/agent request calls it from Cloudflare's shared IPs: don't count it.
    app.use('/oauth', (req, res, next) => (req.path === '/introspect' ? next() : authLimiter(req, res, next)));
    app.use(createMcpAuthRoutes({ allowedOrigins }));

    app.use('/api/auth', authLimiter);
    app.use('/api', createAuthRoutes());

    app.use('/api/upload', uploadLimiter);
    app.use('/api', createUploadRoutes(deps));

    app.use('/api/chat', llmLimiter);
    app.use('/api', createChatRoutes(deps));

    app.use('/api/quiz', llmLimiter);
    app.use('/api', createQuizRoutes(deps));

    app.use('/api/summary', llmLimiter);
    app.use('/api', createSummaryRoutes(deps));

    app.use('/api/interview', llmLimiter);
    app.use('/api', createInterviewRoutes(deps));

    app.use('/api/conversational-ai', llmLimiter);
    app.use('/api', createConversationalAiRoutes(deps));

    app.use('/api', apiLimiter);
    app.use('/api', createTokenRoutes());
    app.use('/api', createHistoryRoutes(deps));
    app.use('/api', createSessionRoutes(deps));

    // Global error handler (must be last)
    app.use(errorHandler);

    // ── Start ────────────────────────────────────────────────────
    httpServer.listen(PORT, () => {
        serverLog.info({
            port: PORT,
            supabase: !!process.env.SUPABASE_URL,
            langsmith: process.env.LANGCHAIN_TRACING_V2 === 'true',
            sessionTTL: `${SESSION_TTL / 60000}min`
        }, 'Server started');
    });
}

startServer().catch(err => {
    serverLog.fatal({ err: err.message }, 'Fatal startup error');
    process.exit(1);
});

// ── Graceful shutdown ────────────────────────────────────────────
// Render/Docker send SIGTERM on redeploy. Without this, live agents are
// killed mid-connection and their LiveKit participants linger server-side,
// so the next deploy's agent collides with a stale participant of the same
// identity and its token gets revoked.
let shuttingDown = false;
function shutdown(signal) {
    if (shuttingDown) return;
    shuttingDown = true;
    serverLog.info({ signal, agents: activeAgents.size + activeConversationalAgents.size }, 'Shutting down, stopping agents');

    for (const [id, agent] of activeAgents) {
        try { agent.stop(); } catch (err) { serverLog.warn({ id, err: err.message }, 'Agent stop failed'); }
    }
    for (const [id, agent] of activeConversationalAgents) {
        try { agent.stop(); } catch (err) { serverLog.warn({ id, err: err.message }, 'Voice agent stop failed'); }
    }
    activeAgents.clear();
    activeConversationalAgents.clear();

    httpServer.close(() => process.exit(0));
    // Don't hang forever on lingering sockets
    setTimeout(() => process.exit(0), 8000).unref();
}

process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));

// A crash in an async callback should be logged, not silently fatal
process.on('unhandledRejection', (reason) => {
    serverLog.error({ err: reason?.message || String(reason) }, 'Unhandled promise rejection');
});
