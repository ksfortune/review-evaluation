const review = document.querySelector("#review");
const count = document.querySelector("#count");
const form = review.form;
const submit = form.querySelector(".submit");
const submitLabel = submit.querySelector(".submit-label");
const idleLabel = submitLabel.textContent;
const provider = document.querySelector("#provider");
const providerNote = document.querySelector("#provider-note");
const feedbackButton = document.querySelector(".feedback-button");
const feedbackStatus = document.querySelector(".feedback-status");
let feedbackTimer;
let feedbackSubmitted = false;

function updateCount() {
  count.textContent = `${review.value.length} / ${review.maxLength}`;
  review.setCustomValidity(review.value && !review.value.trim() ? "Введите текст отзыва." : "");
}

review.addEventListener("input", updateCount);
function updateProviderNote() {
  providerNote.textContent = provider.selectedOptions[0].dataset.note;
}

provider.addEventListener("change", updateProviderNote);
form.addEventListener("submit", () => {
  submit.disabled = true;
  submitLabel.textContent = "Проверяем…";
});
window.addEventListener("pageshow", () => {
  submit.disabled = false;
  submitLabel.textContent = idleLabel;
  updateCount();
  updateProviderNote();
});

function showFeedback({ state, message }) {
  window.clearTimeout(feedbackTimer);
  feedbackStatus.textContent = message;
  feedbackStatus.hidden = !message;
  feedbackStatus.dataset.state = state;
  if (feedbackButton) {
    feedbackButton.disabled = feedbackSubmitted && state !== "failed";
  }
  if (state === "training") {
    feedbackTimer = window.setTimeout(checkFeedback, 1500);
  }
}

async function checkFeedback() {
  try {
    const response = await fetch("/feedback/status", { cache: "no-store" });
    if (!response.ok) {
      throw new Error("Не удалось проверить состояние обучения.");
    }
    showFeedback(await response.json());
  } catch {
    feedbackTimer = window.setTimeout(checkFeedback, 3000);
  }
}

if (feedbackButton) {
  feedbackButton.hidden = false;
  feedbackButton.addEventListener("click", async () => {
    window.clearTimeout(feedbackTimer);
    feedbackButton.disabled = true;
    try {
      const response = await fetch("/feedback", {
        method: "POST",
        body: new URLSearchParams({ token: feedbackButton.dataset.feedback }),
      });
      if (!(response.headers.get("Content-Type") || "").includes("application/json")) {
        throw new Error("Не удалось сохранить исправление. Попробуйте ещё раз.");
      }
      const status = await response.json();
      if (!response.ok) {
        throw new Error(status.message);
      }
      feedbackSubmitted = true;
      showFeedback(status);
    } catch (error) {
      showFeedback({ state: "failed", message: error.message });
    }
  });
}

if (feedbackStatus?.dataset.state === "training") {
  feedbackTimer = window.setTimeout(checkFeedback, 1500);
}
