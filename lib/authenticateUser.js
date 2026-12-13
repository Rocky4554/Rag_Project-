import bcrypt from 'bcryptjs';
import { supabaseAdmin } from './supabase.js';

/** Checks email + password against the users table. Returns { id, email, name } or null. */
export async function authenticateUser(email, password) {
    const { data: user, error } = await supabaseAdmin
        .from('users')
        .select('id, email, name, password_hash')
        .eq('email', email.toLowerCase())
        .single();
    if (error || !user) return null;
    if (!(await bcrypt.compare(password, user.password_hash))) return null;
    return { id: user.id, email: user.email, name: user.name };
}
