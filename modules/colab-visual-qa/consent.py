#!/usr/bin/env python3
"""One-time Desktop OAuth sign-in (PKCE S256, loopback redirect) for ONE scope. Run it on your own computer.

  consent.py --scope colab --client-secret ~/.config/ultra-kit/client.json --out ~/.config/ultra-kit/colab-token.json
  consent.py --scope drive --client-secret ~/.config/ultra-kit/client.json --out ~/.config/ultra-kit/drive-token.json
"""
import argparse, base64, hashlib, http.server, json, os, secrets, sys, time, urllib.parse, urllib.request
from pathlib import Path

SCOPES = {"colab": "https://www.googleapis.com/auth/colaboratory", "drive": "https://www.googleapis.com/auth/drive.file"}
AUTH_URI = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URI = "https://oauth2.googleapis.com/token"


def authorization_url(client, scope, redirect, state, verifier):
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    # include_granted_scopes is left out on purpose: each token file holds exactly one scope
    return AUTH_URI + "?" + urllib.parse.urlencode({
        "response_type": "code", "client_id": client["client_id"], "redirect_uri": redirect, "scope": scope,
        "state": state, "access_type": "offline", "prompt": "consent", "code_challenge": challenge,
        "code_challenge_method": "S256"})


def check_callback(query, state):
    values = urllib.parse.parse_qs(query)
    if not secrets.compare_digest(values.get("state", [""])[0].encode(), state.encode()):
        raise ValueError("state mismatch")
    if "error" in values or "code" not in values:
        raise ValueError("consent was not granted: " + values.get("error", ["no code"])[0])
    return values["code"][0]


def check_token(answer, scope):
    if answer.get("scope", "").split() != [scope]:
        raise ValueError("granted scope is not exactly %s: %r" % (scope, answer.get("scope")))
    if not answer.get("refresh_token"):
        raise ValueError("no refresh token was returned")
    return answer["refresh_token"]


def write_token(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            json.dump(value, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_client(path):
    """The Desktop-app OAuth client, checked before anyone is asked to sign in."""
    data = json.loads(Path(path).read_text())
    client = data.get("installed") if isinstance(data, dict) else None
    if not isinstance(client, dict):
        raise ValueError("%s is not an OAuth client of type Desktop app (no \"installed\" section); create one of that "
                         "type in the Google Cloud console, not a Web application" % path)
    for key in ("client_id", "client_secret"):
        if not isinstance(client.get(key), str) or not client[key]:
            raise ValueError("%s has no installed.%s" % (path, key))
    return client


def check_out(path):
    path = Path(path)
    if path.is_dir():
        raise ValueError("--out %s is a directory; give a file path" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(path.parent, os.W_OK):
        raise ValueError("--out directory %s is not writable" % path.parent)


def wait_for_redirect(state, verifier, client, scope, timeout):
    got = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            values = urllib.parse.parse_qs(parsed.query)
            # only the redirect of this sign-in ends the wait: any local process can reach this port
            ours = parsed.path == "/" and ("code" in values or "error" in values) and secrets.compare_digest(
                values.get("state", [""])[0].encode(), state.encode())
            status, page = 404, "This is not the answer the terminal waits for. Finish the sign-in in the Google tab."
            if ours:
                status, page = 200, "The sign-in was not completed. Return to the terminal." if "error" in values \
                    else "Done. You can close this tab and return to the terminal."
            try:
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(page.encode() + b"\n")
            finally:  # after the page: the program may exit as soon as it has the answer
                if ours:
                    got["query"] = parsed.query

        def log_message(self, *args):
            pass  # the request line carries the authorization code

    # a thread per connection, so that a silent one holds up neither the redirect nor the timeout
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        redirect = "http://127.0.0.1:%d/" % server.server_port
        print("Open this URL and sign in:\n\n" + authorization_url(client, scope, redirect, state, verifier) + "\n")
        deadline = time.monotonic() + timeout
        server.timeout = 1
        while "query" not in got:
            if time.monotonic() > deadline:
                raise ValueError("timed out waiting for the sign-in")
            server.handle_request()
    return got["query"], redirect


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scope", required=True, choices=sorted(SCOPES))
    parser.add_argument("--client-secret", required=True, help="OAuth client JSON of type Desktop app")
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)
    try:
        client = load_client(args.client_secret)
        check_out(args.out)
        scope, state, verifier = SCOPES[args.scope], secrets.token_urlsafe(24), secrets.token_urlsafe(64)
        query, redirect = wait_for_redirect(state, verifier, client, scope, args.timeout)
        body = urllib.parse.urlencode({
            "grant_type": "authorization_code", "code": check_callback(query, state), "client_id": client["client_id"],
            "client_secret": client["client_secret"], "redirect_uri": redirect, "code_verifier": verifier}).encode()
        with urllib.request.urlopen(TOKEN_URI, data=body, timeout=30) as r:
            refresh = check_token(json.load(r), scope)
        write_token(args.out, {"type": "authorized_user", "client_id": client["client_id"],
                               "client_secret": client["client_secret"], "refresh_token": refresh})
    except KeyboardInterrupt:
        print("sign-in cancelled", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError) as e:
        print("sign-in failed: %s" % e, file=sys.stderr)
        if hasattr(e, "close"):  # HTTPError holds the response
            e.close()
        return 1
    print("written (0600): %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
