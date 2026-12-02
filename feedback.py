"""Persist corrections and retrain the local classifier without blocking requests."""
import base64
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
from threading import Lock, Thread

from model import KaggleSentimentModel, LABELS, normalize_text

LOG = logging.getLogger(__name__)


class FeedbackTrainer:
    def __init__(self, model, base_path, dataset, extra=None):
        self.model = model
        self.dataset = dataset
        self.extra = extra
        self.output = base_path.with_suffix(".feedback.joblib")
        self.journal = base_path.with_suffix(".feedback.json")
        self.source_files = (base_path, dataset, extra)
        self.secret = secrets.token_bytes(32)
        self.lock = Lock()
        self.running = False
        self.failed = False
        self.revision = self.trained_revision = 0
        self.corrections = {}

        if self.journal.is_file():
            data = json.loads(self.journal.read_text(encoding="utf-8"))
            self.revision = data["revision"]
            self.corrections = data["corrections"]
        if self.revision and self.output.is_file():
            try:
                candidate = KaggleSentimentModel(self.output)
                revision = candidate.metadata["feedback_revision"]
                if candidate.metadata["sources"] == self.source_signature() and 0 < revision <= self.revision:
                    self.model = candidate
                    self.trained_revision = revision
            except (OSError, ValueError, EOFError, KeyError):
                LOG.warning("Не удалось прочитать ранее переобученную модель. Будет использована исходная.", exc_info=True)
        with self.lock:
            self.start_if_needed()

    def source_signature(self):
        signature = []
        for path in self.source_files:
            if path is None or not path.is_file():
                signature.append(None)
            else:
                info = path.stat()
                signature.append([str(path.resolve()), info.st_size, info.st_mtime_ns])
        return signature

    def token(self, text, predicted):
        content = json.dumps([text, str(predicted)], ensure_ascii=False).encode()
        mac = hmac.digest(self.secret, content, "sha256")
        return base64.urlsafe_b64encode(mac + content).decode("ascii")

    def record(self, token):
        try:
            data = base64.b64decode(token, altchars=b"-_", validate=True)
            signature, content = data[:32], data[32:]
            if not hmac.compare_digest(signature, hmac.digest(self.secret, content, "sha256")):
                raise ValueError("Invalid signature")
            text, predicted = json.loads(content)
            if not isinstance(text, str) or not any(char.isalpha() for char in text) or predicted not in LABELS:
                raise ValueError("Invalid correction")
        except (ValueError, TypeError) as error:
            raise ValueError("Результат устарел. Проверьте отзыв ещё раз.") from error
        label = "negative" if predicted == "positive" else "positive"
        canonical = normalize_text(text)
        with self.lock:
            previous = self.corrections.get(canonical)
            if previous is None or previous[1] != label:
                corrections = {**self.corrections, canonical: [text, label]}
                revision = self.revision + 1
                self.save_corrections(corrections, revision)
                self.corrections = corrections
                self.revision = revision
            self.start_if_needed()
            return self.current_status()

    def save_corrections(self, corrections, revision):
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.journal.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump({"revision": revision, "corrections": corrections}, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.journal)
        finally:
            temporary.unlink(missing_ok=True)

    def start_if_needed(self):
        if not self.running and self.trained_revision < self.revision:
            self.running = True
            self.failed = False
            Thread(target=self.retrain, daemon=True, name="retrain-local-model").start()

    def retrain(self):
        try:
            from train_kaggle import train

            while True:
                with self.lock:
                    corrections = self.corrections
                    revision = self.revision
                signature = self.source_signature()
                train(self.dataset, self.output, self.extra, corrections=corrections,
                      metadata={"feedback_revision": revision, "sources": signature})
                candidate = KaggleSentimentModel(self.output)
                with self.lock:
                    self.model = candidate
                    self.trained_revision = revision
                    if revision == self.revision:
                        self.running = False
                        return
        except Exception:
            LOG.exception("Не удалось переобучить модель")
            with self.lock:
                self.failed = True
                self.running = False

    def status(self):
        with self.lock:
            return self.current_status()

    def current_status(self):
        if self.running:
            return {"state": "training", "message": "Исправление сохранено. Модель переобучается в фоне."}
        if self.failed:
            return {"state": "failed", "message": "Исправление сохранено. Обучение не завершилось. Нажмите ещё раз, чтобы повторить."}
        if self.trained_revision:
            return {"state": "ready", "message": "Модель обновлена. Можно проверить отзыв снова."}
        return {"state": "idle", "message": ""}
