// Run: node mcp_auth/mcp_auth.test.mjs   (needs no real Supabase; login itself is not exercised here)
process.env.SUPABASE_URL ||= 'http://localhost:1';
process.env.SUPABASE_SERVICE_ROLE_KEY ||= 'x';
process.env.SUPABASE_ANON_KEY ||= 'x';
import assert from 'node:assert/strict';
import express from 'express';
// dynamic imports: static ones are hoisted above the env defaults
const { createMcpAuthRoutes } = await import('./index.js');
const { signAccessToken, signRefreshToken } = await import('../lib/jwt.js');

const app = express();
app.use(express.json());
app.use(createMcpAuthRoutes());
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
    const ok = await fetch(q({}));
    const html = await ok.text();
    assert.equal(ok.status, 200);
    assert.ok(html.includes('&lt;b&gt;x&lt;/b&gt;') && !html.includes('<b>x</b>'), 'client_name escaped');

    assert.equal((await post('/oauth/token', { grant_type: 'authorization_code', code: 'bogus', code_verifier: 'v', client_id })).status, 400);
    assert.equal((await post('/oauth/login', { txn: 'bogus', email: 'a@b.c', password: 'p' })).status, 400);

    assert.equal((await post('/oauth/introspect', { token: 'x' })).status, 401, 'introspect needs the secret');
    const web = signAccessToken({ id: 'u1', email: 'a@b.c', name: 'A' });
    assert.equal((await (await post('/oauth/introspect', { token: web }, SECRET)).json()).active, false, 'web session JWT inactive');
    assert.equal((await (await post('/oauth/introspect', { token: signRefreshToken({ id: 'u1' }) }, SECRET)).json()).active, false, 'refresh JWT inactive');
    const mcp = signAccessToken({ id: 'u1', email: 'a@b.c', name: 'A', aud: 'http://localhost:8001/mcp', scope: 'rag', client_id }, 3600);
    const info = await (await post('/oauth/introspect', { token: mcp }, SECRET)).json();
    assert.deepEqual([info.active, info.sub, info.aud], [true, 'u1', 'http://localhost:8001/mcp']);
    assert.equal((await (await post('/oauth/introspect', { token: 'garbage' }, SECRET)).json()).active, false);
    console.log('mcp_auth: all checks passed');
} finally {
    server.close();
    process.exit(process.exitCode ?? 0);
}
