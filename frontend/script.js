function getChatUrl() {
  const isLocalStaticServer =
    (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1") &&
    window.location.port === "5500";

  return isLocalStaticServer ? "http://localhost:8080/chat" : "/chat";
}

async function sendQuestion() {
  const question = document.getElementById("question").value;
  const answerBox = document.getElementById("answer");
  const loading = document.getElementById("loading");

  if (!question.trim()) {
    answerBox.innerText = "Please enter a question.";
    return;
  }

  loading.classList.remove("hidden");
  answerBox.innerText = "";

  try {
    const response = await fetch(getChatUrl(), {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ question })
    });

    const data = await response.json();
    answerBox.innerText = data.answer || "No answer returned.";
  } catch (error) {
    answerBox.innerText = "Error connecting to MedScriptAI backend.";
  } finally {
    loading.classList.add("hidden");
  }
}
