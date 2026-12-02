"""Binary sentiment classifier trained on word and character TF-IDF features."""
from collections import Counter
from math import exp, log, sqrt
from pathlib import Path
import re

DATA = Path(__file__).resolve().parent / "data"
KAGGLE_MODEL = DATA / "kaggle-model.joblib"
LABELS = ("negative", "positive")


def normalize_text(text):
    return " ".join(text.casefold().replace("ё", "е").split())


def load_reviews(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        label, separator, review = line.partition("\t")
        if not separator or label not in LABELS or not review.strip():
            raise ValueError(f"{path}:{number}: ожидается positive или negative, табуляция и отзыв")
        rows.append((label, review))
    return rows


def features(review):
    words = re.findall(r"[^\W_]+", review.casefold().replace("ё", "е"))
    counts = Counter("w:" + word for word in words)
    counts.update("b:" + a + " " + b for a, b in zip(words, words[1:]))
    for word in words:
        padded = "^" + word + "$"
        counts.update(
            "c:" + padded[index : index + size]
            for size in (3, 4)
            for index in range(len(padded) - size + 1)
        )
    return counts


def sigmoid(value):
    return 1 / (1 + exp(-max(-60, min(60, value))))


class SentimentModel:
    source = "Демо"

    def __init__(self, examples):
        if {label for label, _ in examples} != set(LABELS):
            raise ValueError("Нужны примеры обеих тональностей.")
        self.training_size = len(examples)
        counts = [features(review) for _, review in examples]
        document_frequency = Counter(term for row in counts for term in row)
        self.idf = {
            term: log((1 + len(counts)) / (1 + frequency)) + 1
            for term, frequency in document_frequency.items()
        }
        vectors = [self.vectorize(row) for row in counts]
        targets = [int(label == "positive") for label, _ in examples]
        self.weights = dict.fromkeys(self.idf, 0.0)
        self.intercept = 0.0

        # Batch gradient descent with L2 regularization.
        for _ in range(160):
            gradient = dict.fromkeys(self.weights, 0.0)
            intercept_gradient = 0.0
            for vector, target in zip(vectors, targets):
                error = self.probability(vector) - target
                intercept_gradient += error
                for term, value in vector.items():
                    gradient[term] += error * value
            for term, weight in self.weights.items():
                self.weights[term] -= 3 * (gradient[term] / len(vectors) + 0.004 * weight)
            self.intercept -= 3 * intercept_gradient / len(vectors)

    def vectorize(self, counts):
        vector = {
            term: (1 + log(count)) * self.idf[term] * (0.55 if term.startswith("c:") else 1)
            for term, count in counts.items()
            if term in self.idf
        }
        norm = sqrt(sum(value * value for value in vector.values()))
        return {term: value / norm for term, value in vector.items()} if norm else {}

    def probability(self, vector):
        score = self.intercept + sum(self.weights[term] * value for term, value in vector.items())
        return sigmoid(score)

    def predict(self, review):
        vector = self.vectorize(features(review))
        if not vector:
            return None
        probability = self.probability(vector)
        label = "positive" if probability >= 0.5 else "negative"
        return label, round(100 * max(probability, 1 - probability))


class KaggleSentimentModel:
    source = "Kaggle"

    def __init__(self, path):
        import joblib

        # Model files are created locally by train_kaggle.py.
        model = joblib.load(path)
        self.vectorizer = model["vectorizer"]
        self.classifier = model["classifier"]
        self.training_size = model["training_size"]
        self.metadata = model.get("metadata", {})

    def predict(self, review):
        vector = self.vectorizer.transform([review])
        if not vector.nnz:
            return None
        probabilities = self.classifier.predict_proba(vector)[0]
        best = probabilities.argmax()
        return self.classifier.classes_[best], round(100 * probabilities[best])


if __name__ == "__main__":
    model = SentimentModel(load_reviews(DATA / "train.tsv"))
    tests = load_reviews(DATA / "test.tsv")
    correct = 0
    for expected, review in tests:
        result = model.predict(review)
        if result and result[0] == expected:
            correct += 1
        else:
            print(f"Ожидалось {expected}, получено {result}: {review}")
    print(f"Обучающих примеров: {model.training_size}")
    print(f"Совпадения на отдельной выборке: {correct}/{len(tests)} ({correct / len(tests):.1%})")
