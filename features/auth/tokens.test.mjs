import { test } from 'node:test';
import assert from 'node:assert';
import { signAccessToken, signRefreshToken, signResetToken, verifyToken, verifyRefreshToken, verifyResetToken } from '../../core/jwt.js';

test('each token type is accepted only where it belongs', () => {
    const access = signAccessToken({ id: 'u' });
    const refresh = signRefreshToken({ id: 'u' });
    const reset = signResetToken('r', 'u');

    assert.equal(verifyToken(access).id, 'u');
    assert.equal(verifyRefreshToken(refresh).id, 'u');
    assert.equal(verifyResetToken(reset).resetId, 'r');

    assert.throws(() => verifyToken(refresh));
    assert.throws(() => verifyToken(reset));
    assert.throws(() => verifyRefreshToken(access));
    assert.throws(() => verifyRefreshToken(reset));
    assert.throws(() => verifyResetToken(access));
});
