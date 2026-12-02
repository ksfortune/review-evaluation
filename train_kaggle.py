"""Train and evaluate a binary sentiment model on the WB Review Dataset CSV."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion
from threadpoolctl import threadpool_limits

from model import KAGGLE_MODEL, LABELS, normalize_text

RATINGS = {"1": "negative", "2": "negative", "4": "positive", "5": "positive"}


def read_dataset(path, *, require_product=True):
    by_text = {}
    skipped = Counter()
    required = {"rating", "text"}
    if require_product:
        required.add("product_id")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = ";" if ";" in stream.readline() else ","
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=delimiter)
        if missing := required.difference(reader.fieldnames or ()):
            raise ValueError(f"В {path} не хватает столбцов: " + ", ".join(sorted(missing)))
        for row in reader:
            rating = (row["rating"] or "").strip()
            if rating not in RATINGS:
                skipped["нейтральные"] += rating == "3"
                skipped["неизвестная оценка"] += rating != "3"
                continue
            product = (row.get("product_id") or "").strip()
            text = " ".join(
                value for field in ("text", "pros", "cons")
                if (value := (row.get(field) or "").strip())
            )
            canonical = normalize_text(text)
            if (require_product and not product) or not any(char.isalpha() for char in canonical):
                skipped["пустой текст или ID товара"] += 1
                continue
            label = RATINGS[rating]
            if canonical not in by_text:
                by_text[canonical] = (text, label, product)
            else:
                previous = by_text[canonical]
                if previous is not None and previous[1] != label:
                    by_text[canonical] = None
                skipped["повторы"] += 1
    skipped["конфликтующая разметка"] = sum(row is None for row in by_text.values())
    return [row for row in by_text.values() if row is not None], +skipped


def train(csv_path, output, extra_path=None, *, corrections=None, metadata=None):
    rows, skipped = read_dataset(csv_path)
    if len(rows) < 10 or {row[1] for row in rows} != set(LABELS):
        raise ValueError("Для обучения нужны минимум 10 отзывов и обе тональности.")
    texts, labels, products = zip(*rows)
    if len(set(products)) < 2:
        raise ValueError("Для проверки нужны отзывы хотя бы на два разных товара.")

    # The test set contains product IDs never seen during training.
    splitter = GroupShuffleSplit(n_splits=20, test_size=0.2, random_state=42)
    for train_ids, test_ids in splitter.split(texts, labels, groups=products):
        train_labels = [labels[i] for i in train_ids]
        test_labels = [labels[i] for i in test_ids]
        if set(train_labels) == set(test_labels) == set(LABELS):
            break
    else:
        raise ValueError("Не удалось получить обе тональности в каждой части. Нужно больше товаров с отзывами.")

    train_texts = [texts[i] for i in train_ids]
    if extra_path is not None:
        extra_rows, extra_skipped = read_dataset(extra_path, require_product=False)
        known_texts = {normalize_text(text) for text in texts}
        additions = [(text, label) for text, label, _ in extra_rows if normalize_text(text) not in known_texts]
        if len(additions) < len(extra_rows):
            extra_skipped["совпадения с Kaggle"] = len(extra_rows) - len(additions)
        if not additions:
            raise ValueError(f"В {extra_path} нет новых подходящих отзывов.")
        train_texts.extend(text for text, _ in additions)
        train_labels.extend(label for _, label in additions)
        print(f"Добавлено своих отзывов: {len(additions)}")
        if extra_skipped:
            print(f"Пропущено в дополнительном CSV: {dict(extra_skipped)}")

    weights = None
    if corrections:
        # Human corrections supersede any exact matches in the training data.
        corrected = set(corrections)
        uncorrected = [
            (text, label) for text, label in zip(train_texts, train_labels)
            if normalize_text(text) not in corrected
        ]
        train_texts = [text for text, _ in uncorrected]
        train_labels = [label for _, label in uncorrected]
        weights = [1.0] * len(uncorrected)
        for text, label in corrections.values():
            train_texts.append(text)
            train_labels.append(label)
            weights.append(16.0)
        # Exclude entire test groups whose reviews were explicitly corrected.
        corrected_products = {products[i] for i in test_ids if normalize_text(texts[i]) in corrected}
        test_ids = [i for i in test_ids if products[i] not in corrected_products]
        test_labels = [labels[i] for i in test_ids]
        print(f"Добавлено исправлений: {len(corrections)}")
    if set(train_labels) != set(LABELS):
        raise ValueError("После применения исправлений в обучении должны остаться обе тональности.")

    vectorizer = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=70_000)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=70_000)),
    ])
    training_vectors = vectorizer.fit_transform(train_texts)
    classifier = LogisticRegression(max_iter=400, class_weight="balanced")
    with threadpool_limits(limits=2, user_api="blas"):
        classifier.fit(training_vectors, train_labels, sample_weight=weights)

    print(f"Обучение: {len(train_labels)} отзывов, классы {dict(Counter(train_labels))}")
    print(f"Проверка: {len(test_ids)} отзывов, классы {dict(Counter(test_labels))}")
    print(f"Пропущено: {dict(skipped)}")
    if set(test_labels) == set(LABELS):
        test_vectors = vectorizer.transform([texts[i] for i in test_ids])
        predictions = classifier.predict(test_vectors)
        print(f"Accuracy: {accuracy_score(test_labels, predictions):.3f}")
        print(f"Macro F1: {f1_score(test_labels, predictions, average='macro'):.3f}")
        print(classification_report(test_labels, predictions, labels=LABELS, zero_division=0))

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".joblib", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump(
            {"vectorizer": vectorizer, "classifier": classifier, "training_size": len(train_labels),
             "metadata": metadata or {}},
            temporary,
            compress=3,
        )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Модель сохранена в {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Путь к распакованному filtered.csv")
    parser.add_argument("--extra", type=Path, help="Дополнительный UTF-8 CSV со столбцами rating и text")
    parser.add_argument("--output", type=Path, default=KAGGLE_MODEL)
    args = parser.parse_args()
    try:
        train(args.csv, args.output, args.extra)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка обучения: {error}\n")


if __name__ == "__main__":
    main()
