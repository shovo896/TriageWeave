import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.auth import AuthManager


class AuthTests(unittest.TestCase):
    def test_signed_session_tampering_expiration_and_password_rotation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "secret"
            auth = AuthManager("A-Long-Admin-Password!", path, secure_cookie=False)
            token, csrf = auth.issue()
            self.assertEqual(auth.validate(token)["csrf"], csrf)
            self.assertIsNone(auth.validate(token + "x"))
            self.assertIsNone(AuthManager("A-Different-Password!", path, secure_cookie=False).validate(token))
            with patch("app.auth.time.time", return_value=auth.validate(token)["exp"] + 1):
                self.assertIsNone(auth.validate(token))

    def test_password_attempts_are_limited(self):
        with tempfile.TemporaryDirectory() as folder:
            auth = AuthManager("A-Long-Admin-Password!", Path(folder) / "secret", secure_cookie=False)
            for _ in range(5):
                self.assertEqual(auth.check_password("wrong", "one"), "invalid")
            self.assertEqual(auth.check_password("A-Long-Admin-Password!", "one"), "limited")
            self.assertEqual(auth.check_password("A-Long-Admin-Password!", "two"), "ok")

    def test_rejects_weak_secrets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "secret"
            with self.assertRaises(ValueError):
                AuthManager("short", path, secure_cookie=False)
            with self.assertRaises(ValueError):
                AuthManager("A-Long-Admin-Password!", path, secure_cookie=False, inbound_key="short")


if __name__ == "__main__":
    unittest.main()
