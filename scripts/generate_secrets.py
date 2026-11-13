"""Print fresh secrets for .env (JWT signing secret and AES-256 storage key)."""

import base64
import secrets

print(f"MEDVISION_JWT_SECRET={secrets.token_urlsafe(48)}")
print(f"MEDVISION_STORAGE_KEY={base64.b64encode(secrets.token_bytes(32)).decode()}")
print(f"POSTGRES_PASSWORD={secrets.token_urlsafe(24)}")
