import { useState } from "react";
import { useAuth } from "./auth";
import { LoginArt, Mark } from "./brand";

export function Login() {
  const { signIn, error } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    await signIn(email.trim(), password);
    setBusy(false);
  };

  return (
    <main className="login">
      <section className="login-art-col">
        <div>
          <div className="brand-mark" style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Mark size={26} />
            <span className="brand-name">Scentinel</span>
          </div>
          <h1>Scentinel</h1>
          <p className="login-tagline">Sense. Analyze. Detect.</p>
          <LoginArt />
        </div>
        <p className="foot">
          Electronic nose research console. Six sensor sockets, two ADC channels, one
          classification verdict. Actuation is not wired in any environment.
        </p>
      </section>

      <section className="login-form-col">
        <div className="login-card">
          <h2>Sign in to the console</h2>
          <p className="login-lead">
            Monitor sensors, record labelled sessions and manage SVM models.
          </p>

          <form onSubmit={submit} className="login-form" noValidate>
            <div className="field">
              <label htmlFor="email">Email</label>
              <input id="email" name="email" type="email" autoComplete="username" required
                     autoFocus value={email} onChange={(e) => setEmail(e.target.value)} />
            </div>

            <div className="field">
              <label htmlFor="password">Password</label>
              <span className="pw-wrap">
                <input id="password" name="password" type={show ? "text" : "password"}
                       autoComplete="current-password" required value={password}
                       onChange={(e) => setPassword(e.target.value)} />
                <button type="button" className="pw-toggle" aria-pressed={show}
                        aria-label={show ? "Hide password" : "Show password"}
                        onClick={() => setShow((v) => !v)}>
                  {show ? "hide" : "show"}
                </button>
              </span>
            </div>

            <button className="primary" type="submit" disabled={busy || !email || !password}>
              {busy ? "signing in" : "Sign in"}
            </button>
          </form>

          {error && (
            <p className="banner bad" role="alert" style={{ marginTop: 16 }}>
              {error.includes("Invalid login credentials") ? "Email or password is incorrect." : error}
            </p>
          )}

          <p className="login-foot">
            Accounts are created by the project owner. Public registration is disabled.
            Physical actuation stays disabled after sign in.
          </p>
        </div>
      </section>
    </main>
  );
}
