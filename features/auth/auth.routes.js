import { Router } from 'express';
import bcrypt from 'bcryptjs';
import rateLimit from 'express-rate-limit';
import { supabaseAdmin } from '../../core/supabase.js';
import { authenticateUser } from '../../core/authenticateUser.js';
import { signAccessToken, signRefreshToken, verifyRefreshToken, signResetToken, verifyResetToken, cookieOptions } from '../../core/jwt.js';
import { sendOTPEmail, generateOTP } from '../../core/email.js';
import { requireAuth } from '../../core/middleware/auth.js';
import { getUserDocuments, getRecentActivity } from '../../core/db.js';
import { validate, authSignupSchema, authLoginSchema, authForgotSchema, authVerifyOtpSchema, authResetPasswordSchema } from '../../core/validation.js';
import { authLog } from '../../core/logger.js';

const ACCESS_MAX_AGE = 7 * 24 * 60 * 60 * 1000;   // 7 days
const REFRESH_MAX_AGE = 30 * 24 * 60 * 60 * 1000;  // 30 days

function setAuthCookies(res, userId, email, name) {
    const payload = { id: userId, email, name: name || '' };
    const accessToken = signAccessToken(payload);
    const refreshToken = signRefreshToken({ id: userId });

    res.cookie('access_token', accessToken, cookieOptions(ACCESS_MAX_AGE));
    res.cookie('refresh_token', refreshToken, cookieOptions(REFRESH_MAX_AGE));

    return { accessToken, refreshToken };
}

export function createAuthRoutes() {
    const router = Router();

    // Per email, because the per-IP limit alone lets many IPs guess one 6-digit code.
    const otpLimiter = rateLimit({
        windowMs: 15 * 60 * 1000,
        max: 5,
        skipSuccessfulRequests: true,
        keyGenerator: (req) => String(req.body?.email || '').toLowerCase(),
        message: { error: 'Too many attempts, please try again later' },
    });

    // ── Sign Up ─────────────────────────────────────────────────────
    router.post('/auth/signup', validate(authSignupSchema), async (req, res) => {
        try {
            const { email, password, name } = req.validated;

            // Check if email already exists
            const { data: existing } = await supabaseAdmin
                .from('users')
                .select('id')
                .eq('email', email.toLowerCase())
                .single();

            if (existing) return res.status(400).json({ error: 'Email already registered' });

            // Hash password
            const password_hash = await bcrypt.hash(password, 12);

            // Create user
            const { data: user, error } = await supabaseAdmin
                .from('users')
                .insert({ email: email.toLowerCase(), password_hash, name: name || '' })
                .select('id, email, name')
                .single();

            if (error) throw error;

            setAuthCookies(res, user.id, user.email, user.name);

            authLog.info({ email }, 'User signed up');
            res.json({ user: { id: user.id, email: user.email, name: user.name } });
        } catch (error) {
            authLog.error({ err: error.message }, 'Signup error');
            res.status(500).json({ error: 'Signup failed' });
        }
    });

    // ── Login ───────────────────────────────────────────────────────
    router.post('/auth/login', validate(authLoginSchema), async (req, res) => {
        try {
            const { email, password } = req.validated;

            const user = await authenticateUser(email, password);
            if (!user) return res.status(401).json({ error: 'Invalid email or password' });

            setAuthCookies(res, user.id, user.email, user.name);

            authLog.info({ email }, 'User logged in');
            res.json({ user: { id: user.id, email: user.email, name: user.name } });
        } catch (error) {
            authLog.error({ err: error.message }, 'Login error');
            res.status(500).json({ error: 'Login failed' });
        }
    });

    // ── Refresh Token ───────────────────────────────────────────────
    router.post('/auth/refresh', async (req, res) => {
        try {
            const token = req.cookies?.refresh_token;
            if (!token) return res.status(401).json({ error: 'No refresh token' });

            const decoded = verifyRefreshToken(token);

            const { data: user } = await supabaseAdmin
                .from('users')
                .select('id, email, name')
                .eq('id', decoded.id)
                .single();

            if (!user) return res.status(401).json({ error: 'User not found' });

            setAuthCookies(res, user.id, user.email, user.name);
            res.json({ user: { id: user.id, email: user.email, name: user.name } });
        } catch (error) {
            authLog.error({ err: error.message }, 'Refresh error');
            res.status(401).json({ error: 'Invalid refresh token' });
        }
    });

    // ── Get Profile (authenticated) ─────────────────────────────────
    router.get('/auth/profile', requireAuth, async (req, res) => {
        try {
            const [documents, recentActivity] = await Promise.all([
                getUserDocuments(req.user.id),
                getRecentActivity(req.user.id, 5)
            ]);

            res.json({
                user: { id: req.user.id, email: req.user.email, name: req.user.name },
                documents,
                recentActivity
            });
        } catch (error) {
            authLog.error({ err: error.message }, 'Profile error');
            res.status(500).json({ error: 'Failed to load profile' });
        }
    });

    // ── Logout ──────────────────────────────────────────────────────
    router.post('/auth/logout', (req, res) => {
        res.clearCookie('access_token', { path: '/' });
        res.clearCookie('refresh_token', { path: '/' });
        res.json({ message: 'Logged out' });
    });

    // ── Forgot Password — send OTP ──────────────────────────────────
    router.post('/auth/forgot-password', validate(authForgotSchema), async (req, res) => {
        try {
            const { email } = req.validated;

            const { data: user } = await supabaseAdmin
                .from('users')
                .select('id, name')
                .eq('email', email.toLowerCase())
                .single();

            // Always return success to prevent email enumeration
            if (!user) return res.json({ message: 'If that email exists, a reset code has been sent.' });

            // Invalidate previous OTPs
            await supabaseAdmin
                .from('password_resets')
                .update({ used: true })
                .eq('user_id', user.id)
                .eq('used', false);

            // Generate & store OTP
            const otp = generateOTP();
            const expiresAt = new Date(Date.now() + 10 * 60 * 1000); // 10 min

            const { error: insertError } = await supabaseAdmin.from('password_resets').insert({
                user_id: user.id,
                otp,
                expires_at: expiresAt.toISOString(),
            });
            if (insertError) throw insertError;

            // Send email
            await sendOTPEmail(email.toLowerCase(), otp, user.name);

            authLog.info({ email }, 'OTP sent');
            res.json({ message: 'If that email exists, a reset code has been sent.' });
        } catch (error) {
            authLog.error({ err: error.message }, 'Forgot password error');
            res.status(500).json({ error: 'Failed to send reset code' });
        }
    });

    // ── Verify OTP ──────────────────────────────────────────────────
    router.post('/auth/verify-otp', otpLimiter, validate(authVerifyOtpSchema), async (req, res) => {
        try {
            const { email, otp } = req.validated;

            const { data: user } = await supabaseAdmin
                .from('users')
                .select('id')
                .eq('email', email.toLowerCase())
                .single();

            if (!user) return res.status(400).json({ error: 'Invalid email or code' });

            const { data: reset } = await supabaseAdmin
                .from('password_resets')
                .select('id')
                .eq('user_id', user.id)
                .eq('otp', otp)
                .eq('used', false)
                .gte('expires_at', new Date().toISOString())
                .order('created_at', { ascending: false })
                .limit(1)
                .single();

            if (!reset) return res.status(400).json({ error: 'Invalid or expired code' });

            res.json({ valid: true, resetToken: signResetToken(reset.id, user.id) });
        } catch (error) {
            authLog.error({ err: error.message }, 'Verify OTP error');
            res.status(500).json({ error: 'Verification failed' });
        }
    });

    // ── Reset Password ──────────────────────────────────────────────
    router.post('/auth/reset-password', validate(authResetPasswordSchema), async (req, res) => {
        try {
            const { resetToken, newPassword } = req.validated;

            let claims;
            try {
                claims = verifyResetToken(resetToken);
            } catch {
                return res.status(400).json({ error: 'Reset session expired, request a new code' });
            }

            const password_hash = await bcrypt.hash(newPassword, 12);

            // Claim the code in one statement, so a reset token works only once.
            const { data: claimed, error: claimError } = await supabaseAdmin
                .from('password_resets')
                .update({ used: true })
                .eq('id', claims.resetId)
                .eq('user_id', claims.userId)
                .eq('used', false)
                .gte('expires_at', new Date().toISOString())
                .select('id');
            if (claimError) throw claimError;
            if (!claimed?.length) return res.status(400).json({ error: 'Reset session expired, request a new code' });

            const { error: updateError } = await supabaseAdmin
                .from('users')
                .update({ password_hash })
                .eq('id', claims.userId);
            if (updateError) throw updateError;

            authLog.info({ userId: claims.userId }, 'Password reset successful');
            res.json({ message: 'Password reset successfully' });
        } catch (error) {
            authLog.error({ err: error.message }, 'Reset password error');
            res.status(500).json({ error: 'Password reset failed' });
        }
    });

    return router;
}
