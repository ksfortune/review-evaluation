"""Local Python web application with server-rendered HTML."""
import argparse
from functools import partial
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, urlsplit

from feedback import FeedbackTrainer
from llm import LLMError, PROVIDER_NAMES, ReviewLLM
from model import DATA, KAGGLE_MODEL, KaggleSentimentModel, SentimentModel, load_reviews

WEB = Path(__file__).resolve().parent / "web"
MAX_REVIEW = 3000
MAX_BODY = MAX_REVIEW * 12 + 1024
TITLES = {"positive": "Положительный", "negative": "Отрицательный"}
STATIC = {
    "/style.css": ("style.css", "text/css"),
    "/ui.js": ("ui.js", "text/javascript"),
}


def result_card(title, subtitle, marker, label=None, message="", score=None, feedback_control="", feedback_status=""):
    status = TITLES[label] if label else "Ожидает анализа"
    tone = label or "pending"
    if label is None and message:
        status = "Без оценки" if marker == "local" else "Недоступна"
        tone = "unavailable"
    if not message:
        message = "Здесь появится результат после проверки."
    if score is not None:
        message = f"Уверенность классификатора · {score} %"
    return (
        f'<article class="result {marker}"><header class="result-heading">'
        f'<span class="marker" aria-hidden="true"></span><div><h3>{escape(title)}</h3>'
        f'<p>{escape(subtitle)}</p></div></header>'
        f'<div class="verdict"><div class="verdict-heading"><span class="sentiment {tone}">{escape(status)}</span>'
        f'{feedback_control}</div><p>{escape(message)}</p>{feedback_status}</div></article>'
    )


class ReviewApp:
    def __init__(self, provider, model=None, feedback=None):
        self.model = model if model is not None else SentimentModel(load_reviews(DATA / "train.tsv"))
        self.feedback = feedback
        self.default_provider = provider
        self.providers = {}
        for name in (("off",) if provider == "off" else PROVIDER_NAMES):
            llm = ReviewLLM(name)
            if name != "openai" or llm.api_key or provider == "openai":
                self.providers[name] = llm
        self.template = Template((WEB / "index.html").read_text(encoding="utf-8"))

    def page(self, review="", error="", analyze=False, provider=None):
        selected = provider or self.default_provider
        llm = self.providers[selected]
        model = self.feedback.model if self.feedback else self.model
        local_label = llm_label = score = None
        local_message = llm_message = comparison = ""
        if analyze:
            local_result = model.predict(review)
            if local_result:
                local_label, score = local_result
            else:
                local_message = "В тексте мало знакомых модели слов или фрагментов."
            if selected == "off":
                llm_message = llm.note
            else:
                try:
                    llm_label, llm_message = llm.predict(review)
                except LLMError as failure:
                    llm_message = str(failure)
            if local_label and llm_label:
                comparison = "Модели согласны" if local_label == llm_label else "Модели разошлись во мнениях"

        options = "".join(
            f'<option value="{name}" data-note="{escape(option.note)}"'
            f'{" selected" if selected == name else ""}>{escape(option.provider_name)}</option>'
            for name, option in self.providers.items()
        )
        subtitle = f"{llm.provider_name} · {llm.name}" if selected != "off" else llm.name

        feedback_control = feedback_status = ""
        if self.feedback is not None:
            status = self.feedback.status()
            message = status["message"] if status["state"] in ("training", "failed") else ""
            feedback_status = (
                f'<p class="feedback-status" role="status" data-state="{status["state"]}"'
                f'{" hidden" if not message else ""}>{escape(message)}</p>'
            )
            if local_label and any(char.isalpha() for char in review):
                token = self.feedback.token(review, local_label)
                opposite = "negative" if local_label == "positive" else "positive"
                feedback_control = (
                    f'<button class="feedback-button" type="button" data-feedback="{escape(token)}"'
                    f' title="Исправить оценку на «{TITLES[opposite]}»" hidden>Ответ неверный</button>'
                )

        return self.template.substitute(
            review=escape(review),
            limit=MAX_REVIEW,
            count=len(review),
            provider_options=options,
            provider_note=escape(llm.note),
            local_card=result_card(
                "Своя модель", f"{model.source} · TF-IDF · {model.training_size} примеров",
                "local", local_label, local_message, score, feedback_control, feedback_status,
            ),
            llm_card=result_card("Большая языковая модель", subtitle, "llm", llm_label, llm_message),
            error=f'<p class="error" role="alert">{escape(error)}</p>' if error else "",
            comparison=f'<p class="comparison">{escape(comparison)}</p>' if comparison else "",
        )


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, app, **kwargs):
        self.app = app
        super().__init__(*args, **kwargs)

    def reply(self, status, body, mime="text/html"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; form-action 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.reply(200, self.app.page())
        elif path == "/feedback/status" and self.app.feedback is not None:
            self.reply_json(200, self.app.feedback.status())
        elif path in STATIC:
            filename, mime = STATIC[path]
            self.reply(200, (WEB / filename).read_bytes(), mime)
        else:
            self.reply(404, "Страница не найдена.", "text/plain")

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/", "/feedback") or (path == "/feedback" and self.app.feedback is None):
            self.reply(404, "Страница не найдена.", "text/plain")
            return
        port = self.server.server_port
        local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            local_hosts.update(("127.0.0.1", "localhost"))
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host not in local_hosts or (origin is not None and origin != f"http://{host}"):
            self.reply(403, self.app.page(error="Откройте локальный адрес сайта из терминала."))
            return
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            self.reply(415, self.app.page(error="Отправьте текст через форму на странице."))
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
            if size < 0:
                raise ValueError("Negative length")
        except ValueError:
            self.reply(400, self.app.page(error="Некорректный запрос."))
            return
        if size > MAX_BODY:
            self.reply(413, self.app.page(error=f"Введите до {MAX_REVIEW} символов."))
            return
        try:
            fields = parse_qs(
                self.rfile.read(size).decode("utf-8"), keep_blank_values=True,
                errors="strict", max_num_fields=4,
            )
        except (UnicodeError, ValueError):
            self.reply(400, self.app.page(error="Некорректный текст отзыва."))
            return
        if path == "/feedback":
            token = fields.get("token", [""])[0]
            try:
                status = self.app.feedback.record(token)
            except ValueError as error:
                self.reply_json(400, {"message": str(error)})
            except OSError:
                self.reply_json(500, {"message": "Не удалось сохранить исправление. Проверьте доступ к папке data."})
            else:
                self.reply_json(202 if status["state"] == "training" else 200, status)
            return
        review = fields.get("review", [""])[0].strip()
        provider = fields.get("provider", [self.app.default_provider])[0]
        if provider not in self.app.providers:
            self.reply(400, self.app.page(error="Выберите LLM из списка."))
        elif not review:
            self.reply(400, self.app.page(error="Введите текст отзыва.", provider=provider))
        elif len(review) > MAX_REVIEW:
            self.reply(413, self.app.page(error=f"Введите до {MAX_REVIEW} символов.", provider=provider))
        else:
            self.reply(200, self.app.page(review=review, analyze=True, provider=provider))

    def reply_json(self, status, data):
        self.reply(status, json.dumps(data, ensure_ascii=False), "application/json")


def main():
    parser = argparse.ArgumentParser(description="Локальный анализ тональности отзывов")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, help="Путь к модели, сохранённой командой train_kaggle.py")
    parser.add_argument("--dataset", type=Path, default=DATA / "filtered.csv",
                        help="CSV Kaggle для фонового обучения")
    parser.add_argument("--extra-reviews", type=Path, help="Ваш дополнительный CSV для фонового обучения")
    parser.add_argument(
        "--llm", choices=PROVIDER_NAMES, default="ollama",
        help="Провайдер по умолчанию. off запускает сайт без доступа к LLM.",
    )
    args = parser.parse_args()
    path = args.model or (KAGGLE_MODEL if KAGGLE_MODEL.is_file() else None)
    try:
        model = KaggleSentimentModel(path) if path is not None else None
    except ModuleNotFoundError:
        parser.exit(1, "Установите зависимости модели: python -m pip install -r requirements.txt\n")
    except (OSError, EOFError, ValueError, KeyError) as error:
        parser.exit(1, f"Не удалось загрузить обученную модель: {error}\n")
    if model is None:
        model = SentimentModel(load_reviews(DATA / "train.tsv"))
    feedback = None
    if args.dataset.is_file():
        try:
            feedback = FeedbackTrainer(model, path or KAGGLE_MODEL, args.dataset, args.extra_reviews)
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"Не удалось прочитать сохранённые исправления: {error}\n")
    app = ReviewApp(args.llm, model, feedback)
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, app=app)) as server:
        print(f"Тон отзыва · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
