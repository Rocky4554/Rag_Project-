import jwt from 'jsonwebtoken';

const SECRET = process.env.JWT_SECRET || 'rag-learn-secret-change-in-production';
const ACCESS_EXPIRY = '7d';
const REFRESH_EXPIRY = '30d';

export function signAccessToken(payload, expiresIn = ACCESS_EXPIRY) {
    return jwt.sign(payload, SECRET, { expiresIn });
}

export function signRefreshToken(payload) {
    return jwt.sign({ ...payload, type: 'refresh' }, SECRET, { expiresIn: REFRESH_EXPIRY });
}

export function verifyToken(token) {
    const decoded = jwt.verify(token, SECRET);
    if (decoded.type === 'refresh') throw new Error('Refresh token used as access token');
    return decoded;
}

export function verifyRefreshToken(token) {
    const decoded = jwt.verify(token, SECRET);
    if (decoded.type !== 'refresh') throw new Error('Not a refresh token');
    return decoded;
}

// Separate key, so a reset token can never pass as a login token.
const RESET_SECRET = `${SECRET}:password-reset`;

export function signResetToken(resetId, userId) {
    return jwt.sign({ resetId, userId }, RESET_SECRET, { expiresIn: '10m' });
}

export function verifyResetToken(token) {
    return jwt.verify(token, RESET_SECRET);
}

/** Cookie options for httpOnly secure cookies */
export function cookieOptions(maxAgeMs) {
    const isProd = process.env.NODE_ENV === 'production';
    return {
        httpOnly: true,
        secure: isProd,
        sameSite: isProd ? 'none' : 'lax',
        maxAge: maxAgeMs,
        path: '/',
    };
}
