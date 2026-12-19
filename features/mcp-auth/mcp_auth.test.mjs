// Run: node --test features/mcp-auth/mcp_auth.test.mjs   (needs no real Supabase; login itself is not exercised here)
process.env.SUPABASE_URL ||= 'http://localhost:1';
process.env.SUPABASE_SERVICE_ROLE_KEY ||= 'x';
process.env.SUPABASE_ANON_KEY ||= 'x';
import assert from 'node:assert/strict';
import express from 'express';
import cookieParser from 'cookie-parser';
import crypto from 'node:crypto';
// dynamic imports: static ones are hoisted above the env defaults
const { createMcpAuthRoutes } = await import('./index.js');
const { signAccessToken, signRefreshToken } = await import('../../core/jwt.js');

const app = express();
app.use(express.json());
app.use(cookieParser());
const ORIGIN = 'http://localhost:3000';
app.use(createMcpAuthRoutes({ allowedOrigins: [ORIGIN] }));
const server = app.listen(0);
const base = `http://localhost:${server.address().port}`;
const SECRET = { Authorization: 'Bearer dev-introspection-secret' };
const post = (path, body, headers = {}, json = false) => fetch(base + path, {
    method: 'POST', redirect: 'manual',
    headers: { 'Content-Type': json ? 'application/json' : 'application/x-www-form-urlencoded', ...headers },
    body: json ? JSON.stringify(body) : new URLSearchParams(body),
});

try {
    const meta = await (await fetch(`${base}/.well-known/oauth-authorization-server`)).json();
    assert.deepEqual(meta.code_challenge_methods_supported, ['S256']);

    const bad = await post('/oauth/register', { redirect_uris: ['javascript:alert(1)'] }, {}, true);
    assert.equal(bad.status, 400);
    const reg = await post('/oauth/register', { client_name: '<b>x</b>', redirect_uris: ['http://localhost:3030/callback'] }, {}, true);
    assert.equal(reg.status, 201);
    const { client_id } = await reg.json();

    const q = (o) => `${base}/oauth/authorize?` + new URLSearchParams({ client_id, redirect_uri: 'http://localhost:3030/callback', response_type: 'code', code_challenge: 'abc', code_challenge_method: 'S256', state: 's', ...o });
    assert.equal((await fetch(q({ redirect_uri: 'http://evil.example/cb' }), { redirect: 'manual' })).status, 400, 'unregistered redirect_uri');
    assert.equal((await fetch(q({ client_id: 'nope' }), { redirect: 'manual' })).status, 400, 'unknown client');
    const noPkce = await fetch(q({ code_challenge_method: 'plain' }), { redirect: 'manual' });
    assert.equal(noPkce.status, 302);
    assert.match(noPkce.headers.get('location'), /error=invalid_request/);
    // authorize now hands off to the frontend page
    const verifier = 'v'.repeat(43);
    const challenge = crypto.createHash('sha256').update(verifier).digest('base64url');
    const start = await fetch(q({ code_challenge: challenge }), { redirect: 'manual' });
    assert.equal(start.status, 302);
    const loc = new URL(start.headers.get('location'));
    assert.equal(loc.origin + loc.pathname, 'http://localhost:3000/mcp/authorize');
    const txn = loc.searchParams.get('txn');
    const info0 = await (await fetch(`${base}/oauth/txn?txn=${txn}`)).json();
    assert.deepEqual(info0, { client_name: '<b>x</b>', redirect_host: 'localhost:3030' });
    assert.equal((await fetch(`${base}/oauth/txn?txn=bogus`)).status, 400);

    // consent guards: JSON only, allowed Origin only, session cookie required, bogus txn rejected
    const consent = (body, headers = {}) => fetch(base + '/oauth/consent', { method: 'POST', redirect: 'manual', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) });
    const session = { Cookie: 'access_token=' + signAccessToken({ id: 'u1', email: 'a@b.c', name: 'A' }), Origin: ORIGIN };
    assert.equal((await post('/oauth/consent', { txn, decision: 'allow' }, session)).status, 415, 'form-encoded rejected');
    assert.equal((await consent({ txn, decision: 'allow' }, { ...session, Origin: 'http://evil.example' })).status, 403, 'foreign origin');
    assert.equal((await consent({ txn, decision: 'allow' }, { Origin: ORIGIN })).status, 401, 'no session cookie');
    assert.equal((await consent({ txn: 'bogus', decision: 'allow' }, session)).status, 400, 'bogus txn');

    // deny: access_denied with state, and the txn is spent
    const deny = await (await consent({ txn, decision: 'deny' }, session)).json();
    assert.match(deny.redirect, /^http:\/\/localhost:3030\/callback\?error=access_denied/);
    assert.equal((await consent({ txn, decision: 'allow' }, session)).status, 400, 'txn single-use');

    // allow -> code -> token (PKCE) -> introspect active
    const txn2 = new URL((await fetch(q({ code_challenge: challenge }), { redirect: 'manual' })).headers.get('location')).searchParams.get('txn');
    const allow = await (await consent({ txn: txn2, decision: 'allow' }, session)).json();
    const code = new URL(allow.redirect).searchParams.get('code');
    assert.ok(code);
    assert.equal((await post('/oauth/token', { grant_type: 'authorization_code', code, code_verifier: 'wrong'.repeat(9), client_id, redirect_uri: 'http://localhost:3030/callback' })).status, 400, 'bad verifier');
    const txn3 = new URL((await fetch(q({ code_challenge: challenge }), { redirect: 'manual' })).headers.get('location')).searchParams.get('txn');
    const code3 = new URL((await (await consent({ txn: txn3, decision: 'allow' }, session)).json()).redirect).searchParams.get('code');
    const tok = await (await post('/oauth/token', { grant_type: 'authorization_code', code: code3, code_verifier: verifier, client_id, redirect_uri: 'http://localhost:3030/callback' })).json();
    assert.equal((await (await post('/oauth/introspect', { token: tok.access_token }, SECRET)).json()).active, true, 'issued token introspects active');

    assert.equal((await post('/oauth/token', { grant_type: 'authorization_code', code: 'bogus', code_verifier: 'v', client_id })).status, 400);

    assert.equal((await post('/oauth/introspect', { token: 'x' })).status, 401, 'introspect needs the secret');
    const web = signAccessToken({ id: 'u1', email: 'a@b.c', name: 'A' });
    assert.equal((await (await post('/oauth/introspect', { token: web }, SECRET)).json()).active, false, 'web session JWT inactive');
    assert.equal((await (await post('/oauth/introspect', { token: signRefreshToken({ id: 'u1' }) }, SECRET)).json()).active, false, 'refresh JWT inactive');
    const mcp = signAccessToken({ id: 'u1', email: 'a@b.c', name: 'A', aud: 'http://localhost:8001/mcp', scope: 'rag', client_id }, 3600);
    const info = await (await post('/oauth/introspect', { token: mcp }, SECRET)).json();
    assert.deepEqual([info.active, info.sub, info.aud], [true, 'u1', 'http://localhost:8001/mcp']);
    assert.equal((await (await post('/oauth/introspect', { token: 'garbage' }, SECRET)).json()).active, false);

    // Ask AI widget: session cookie -> short agent token that introspects with the agent audience
    assert.equal((await post('/oauth/agent-token', {}, { Origin: ORIGIN })).status, 401, 'agent-token needs a session');
    assert.equal((await post('/oauth/agent-token', {}, { ...session, Origin: 'http://evil.example' })).status, 403, 'agent-token foreign origin');
    const agentTok = await (await post('/oauth/agent-token', {}, session)).json();
    const agentInfo = await (await post('/oauth/introspect', { token: agentTok.access_token }, SECRET)).json();
    assert.deepEqual([agentInfo.active, agentInfo.sub, agentInfo.aud, agentTok.expires_in], [true, 'u1', 'http://localhost:8787/agent', 900]);
    assert.equal((await post('/oauth/agent-token', {}, { Cookie: 'access_token=' + agentTok.access_token, Origin: ORIGIN })).status, 401, 'agent token cannot mint another');
    assert.equal((await post('/oauth/agent-token', {}, { Cookie: 'access_token=' + mcp, Origin: ORIGIN })).status, 401, 'MCP token cannot mint an agent token');
    console.log('mcp_auth: all checks passed');
} finally {
    server.close();
    process.exit(process.exitCode ?? 0);
}
