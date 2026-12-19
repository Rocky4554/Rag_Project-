import { Router, urlencoded } from 'express';
import crypto from 'crypto';
import { requireAuth } from '../../core/middleware/auth.js';
import { signAccessToken, verifyToken } from '../../core/jwt.js';
import { authLog } from '../../core/logger.js';

/**
 * OAuth 2.1 authorization server for the MCP server (mcp-oauth/mcp_server.py).
 * Users are rag_project's own users. Endpoints:
 *   GET  /.well-known/oauth-authorization-server   RFC 8414 metadata
 *   POST /oauth/register                           RFC 7591 dynamic client registration
 *   GET  /oauth/authorize                          validates the request, then redirects to the frontend page
 *                                                  ${FRONTEND_URL}/mcp/authorize?txn=... (real login + Allow/Deny UI)
 *   GET  /oauth/txn?txn=                           client name + redirect host for that page to display
 *   POST /oauth/agent-token                        web session cookie -> 15-min token for the Ask AI agent (aud = AGENT_RESOURCE)
 *   POST /oauth/consent                            JSON {txn, decision}, user from the web session cookie;
 *                                                  returns {redirect} (code on allow, access_denied on deny)
 *   POST /oauth/token                              code -> access token (PKCE verified)
 *   POST /oauth/introspect                         RFC 7662, called by the MCP server
 *
 * The access token is a rag_project JWT (same secret) with aud/scope/client_id added, so the MCP
 * server can forward it as the `access_token` cookie and requireAuth treats the caller as that user.
 */

const PORT = process.env.PORT || 3000;
const ISSUER = process.env.MCP_AUTH_ISSUER || `http://localhost:${PORT}`;
const RESOURCE = process.env.MCP_RESOURCE_URL || 'http://localhost:8001/mcp';
const FRONTEND_URL = (process.env.FRONTEND_URL || 'http://localhost:3000').replace(/\/$/, '');
const SCOPE = 'rag';
const AGENT_RESOURCE = process.env.AGENT_RESOURCE_URL || 'http://localhost:8787/agent';
const AGENT_TOKEN_TTL_S = 15 * 60;
const TOKEN_TTL_S = 3600;
const CODE_TTL_MS = 5 * 60 * 1000;
const TXN_TTL_MS = 10 * 60 * 1000;

const isProd = process.env.NODE_ENV === 'production';
if (isProd && !process.env.INTROSPECTION_SECRET) {
    throw new Error('INTROSPECTION_SECRET must be set in production');
}
const INTROSPECTION_SECRET = process.env.INTROSPECTION_SECRET || 'dev-introspection-secret';

// shortcut: clients, pending logins and codes live in memory; a restart invalidates them (clients must
// re-register, users re-login). Move to a DB/Redis before running more than one instance.
const clients = new Map();  // client_id -> registered client metadata
const pending = new Map();  // txn -> { params, expiresAt }
const codes = new Map();    // code -> { ..., expiresAt }
setInterval(() => {
    const now = Date.now();
    for (const m of [pending, codes]) for (const [k, v] of m) if (v.expiresAt < now) m.delete(k);
}, 60_000).unref();

const form = urlencoded({ extended: false });
const b64url = (buf) => buf.toString('base64url');
const sameString = (a, b) => {
    const x = Buffer.from(String(a)), y = Buffer.from(String(b));
    return x.length === y.length && crypto.timingSafeEqual(x, y);
};
const oauthError = (res, error, description, status = 400) =>
    res.status(status).set('Cache-Control', 'no-store').json({ error, error_description: description });

function redirectWith(redirectUri, params) {
    const url = new URL(redirectUri);
    for (const [k, v] of Object.entries(params)) if (v != null) url.searchParams.set(k, v);
    return url.toString();
}

export function createMcpAuthRoutes({ allowedOrigins = [] } = {}) {
    const router = Router();

    router.get('/.well-known/oauth-authorization-server', (req, res) => {
        res.json({
            // Trailing slash on purpose: the MCP server advertises this AS as a normalized URL ("…:3000/") and the
            // MCP SDK client compares the metadata issuer to it exactly.
            issuer: `${ISSUER}/`,
            authorization_endpoint: `${ISSUER}/oauth/authorize`,
            token_endpoint: `${ISSUER}/oauth/token`,
            registration_endpoint: `${ISSUER}/oauth/register`,
            introspection_endpoint: `${ISSUER}/oauth/introspect`,
            scopes_supported: [SCOPE],
            response_types_supported: ['code'],
            grant_types_supported: ['authorization_code'],
            code_challenge_methods_supported: ['S256'],
            token_endpoint_auth_methods_supported: ['none'],
        });
    });

    router.post('/oauth/register', (req, res) => {
        const { client_name, redirect_uris } = req.body || {};
        const valid = Array.isArray(redirect_uris) && redirect_uris.length > 0 && redirect_uris.length <= 10 &&
            redirect_uris.every((u) => {
                try { return ['http:', 'https:'].includes(new URL(u).protocol); } catch { return false; }
            });
        if (!valid) return oauthError(res, 'invalid_redirect_uri', 'redirect_uris must be a list of http(s) URLs');
        const client = {
            client_id: crypto.randomUUID(),
            client_id_issued_at: Math.floor(Date.now() / 1000),
            client_name: String(client_name || 'MCP client').slice(0, 100),
            redirect_uris,
            grant_types: ['authorization_code'],
            response_types: ['code'],
            token_endpoint_auth_method: 'none',
            scope: SCOPE,
        };
        clients.set(client.client_id, client);
        res.status(201).json(client);
    });

    router.get('/oauth/authorize', (req, res) => {
        const q = req.query;
        const client = clients.get(q.client_id);
        // Until client + redirect_uri are verified, errors are shown here, never redirected (open redirect).
        if (!client) return res.status(400).send('Unknown client_id');
        if (!client.redirect_uris.includes(q.redirect_uri)) return res.status(400).send('redirect_uri not registered');

        const fail = (error, description) =>
            res.redirect(302, redirectWith(q.redirect_uri, { error, error_description: description, state: q.state }));
        if (q.response_type !== 'code') return fail('unsupported_response_type', 'response_type must be code');
        if (!q.code_challenge || q.code_challenge_method !== 'S256') return fail('invalid_request', 'PKCE with S256 is required');
        if (q.resource && q.resource !== RESOURCE) return fail('invalid_target', 'unknown resource');
        if (q.scope && q.scope.split(' ').some((s) => s !== SCOPE)) return fail('invalid_scope', `only "${SCOPE}" is supported`);

        // Our own transaction id, not the client's `state`, keys the login.
        const txn = crypto.randomBytes(16).toString('base64url');
        pending.set(txn, {
            expiresAt: Date.now() + TXN_TTL_MS,
            params: {
                client_id: client.client_id,
                redirect_uri: q.redirect_uri,
                code_challenge: q.code_challenge,
                state: q.state,
                resource: q.resource || RESOURCE,
            },
        });
        res.set('Cache-Control', 'no-store').redirect(302, `${FRONTEND_URL}/mcp/authorize?txn=${encodeURIComponent(txn)}`);
    });

    // What the frontend page shows before the user decides. Reveals nothing but the client's own registration.
    router.get('/oauth/txn', (req, res) => {
        const tx = pending.get(String(req.query.txn || ''));
        if (!tx || tx.expiresAt < Date.now()) return res.status(400).json({ error: 'Request expired, start again from your app' });
        res.set('Cache-Control', 'no-store').json({
            client_name: clients.get(tx.params.client_id)?.client_name || 'App',
            redirect_host: new URL(tx.params.redirect_uri).host,
        });
    });

    // The txn is not a CSRF token (an attacker can start their own authorize and get a valid one), so
    // this requires JSON (forces a CORS preflight) and an allowed Origin, plus the user's own session cookie.
    const guardConsent = (req, res, next) => {
        if (!req.is('application/json')) return res.status(415).json({ error: 'JSON required' });
        if (!allowedOrigins.includes(req.headers.origin)) return res.status(403).json({ error: 'Origin not allowed' });
        next();
    };
    router.post('/oauth/consent', guardConsent, requireAuth, (req, res) => {
        const { txn, decision } = req.body || {};
        const tx = pending.get(txn);
        if (!tx || tx.expiresAt < Date.now()) return res.status(400).json({ error: 'Request expired, start again from your app' });
        pending.delete(txn); // single-use: one decision per transaction

        const user = req.user;
        if (decision !== 'allow') {
            authLog.info({ email: user.email, client_id: tx.params.client_id }, 'MCP OAuth consent denied');
            return res.json({ redirect: redirectWith(tx.params.redirect_uri, { error: 'access_denied', error_description: 'The user denied the request', state: tx.params.state }) });
        }
        const code = crypto.randomBytes(32).toString('base64url');
        codes.set(code, { ...tx.params, user, expiresAt: Date.now() + CODE_TTL_MS });
        authLog.info({ email: user.email, client_id: tx.params.client_id }, 'MCP OAuth consent allowed');
        res.json({ redirect: redirectWith(tx.params.redirect_uri, { code, state: tx.params.state }) });
    });

    router.post('/oauth/token', form, (req, res) => {
        const { grant_type, code, code_verifier, client_id, redirect_uri, resource } = req.body || {};
        if (grant_type !== 'authorization_code') return oauthError(res, 'unsupported_grant_type', 'only authorization_code is supported');
        if (typeof code !== 'string' || typeof code_verifier !== 'string') return oauthError(res, 'invalid_request', 'code and code_verifier are required');

        const entry = codes.get(code);
        codes.delete(code); // single-use, even if the checks below fail
        if (!entry || entry.expiresAt < Date.now()) return oauthError(res, 'invalid_grant', 'invalid or expired code');
        if (entry.client_id !== client_id || entry.redirect_uri !== redirect_uri) return oauthError(res, 'invalid_grant', 'client_id or redirect_uri mismatch');
        if (resource && resource !== entry.resource) return oauthError(res, 'invalid_target', 'resource mismatch');
        const challenge = b64url(crypto.createHash('sha256').update(code_verifier).digest());
        if (!sameString(challenge, entry.code_challenge)) return oauthError(res, 'invalid_grant', 'PKCE verification failed');

        const access_token = signAccessToken(
            { id: entry.user.id, email: entry.user.email, name: entry.user.name || '', aud: entry.resource, scope: SCOPE, client_id: entry.client_id },
            TOKEN_TTL_S,
        );
        // shortcut: no refresh tokens, clients re-run the login after 1h.
        res.set('Cache-Control', 'no-store').json({ access_token, token_type: 'Bearer', expires_in: TOKEN_TTL_S, scope: SCOPE });
    });

    // The Ask AI widget can't read the httpOnly session cookie, so it trades it for a short bearer token
    // the agent Worker verifies through /oauth/introspect, exactly like an MCP token.
    router.post('/oauth/agent-token', (req, res) => {
        if (!allowedOrigins.includes(req.headers.origin)) return res.status(403).json({ error: 'Origin not allowed' });
        let u;
        try { u = verifyToken(String(req.cookies?.access_token || '')); } catch { return res.status(401).json({ error: 'Not authenticated' }); }
        // Only a real web session may mint: agent/MCP tokens (they carry aud) can't renew themselves forever.
        if (u.aud) return res.status(401).json({ error: 'Not authenticated' });
        const access_token = signAccessToken(
            { id: u.id, email: u.email, name: u.name || '', aud: AGENT_RESOURCE, scope: SCOPE, client_id: 'answerflow-web' },
            AGENT_TOKEN_TTL_S,
        );
        res.set('Cache-Control', 'no-store').json({ access_token, token_type: 'Bearer', expires_in: AGENT_TOKEN_TTL_S });
    });

    router.post('/oauth/introspect', form, (req, res) => {
        if (!sameString(req.headers.authorization || '', `Bearer ${INTROSPECTION_SECRET}`)) {
            return oauthError(res, 'invalid_client', 'bad introspection credentials', 401);
        }
        try {
            const t = verifyToken(String(req.body?.token || ''));
            // Web session and refresh JWTs share the secret; only tokens minted here carry aud + scope + client_id.
            if (!t.aud || !t.scope || !t.client_id) return res.json({ active: false });
            res.json({ active: true, client_id: t.client_id, scope: t.scope, exp: t.exp, sub: t.id, aud: t.aud, iss: ISSUER, token_type: 'Bearer' });
        } catch {
            res.json({ active: false });
        }
    });

    return router;
}
