#!/usr/bin/env python3
import os
import json
import base64
import getpass
from pathlib import Path
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.fernet import Fernet

def main():
    root = Path(__file__).resolve().parents[1]
    env_path = root / ".env"
    out_path = root / ".env.enc"
    if not env_path.exists():
        raise SystemExit(f"Missing {env_path}")

    passphrase = os.getenv("GRAPHRAG_ENV_PASSPHRASE", "")
    if not passphrase:
        passphrase = getpass.getpass("Enter passphrase to encrypt .env: ").strip()
    if not passphrase:
        raise SystemExit("Empty passphrase not allowed")

    salt = os.urandom(16)
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=200_000)
    key = base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))
    token = Fernet(key).encrypt(env_path.read_text(encoding="utf-8").encode("utf-8"))

    payload = {"salt": base64.b64encode(salt).decode("utf-8"), "token": token.decode("utf-8")}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")

if __name__ == "__main__":
    main()
