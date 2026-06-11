"""Gradio demo UI for Sentiment & Search API."""

import os
import pandas as pd
import gradio as gr
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")


def predict(text: str, dataset: str) -> dict:
    r = requests.post(f"{API_URL}/predict", json={"text": text, "dataset": dataset}, timeout=10)
    r.raise_for_status()
    return r.json()


def search(query: str, sentiment_filter: str, top_k: int) -> list:
    payload = {"query": query, "top_k": top_k}
    if sentiment_filter != "all":
        payload["sentiment_filter"] = sentiment_filter
    r = requests.post(f"{API_URL}/search", json=payload, timeout=10)
    r.raise_for_status()
    return r.json()["results"]


def predict_ui(text, dataset):
    result = predict(text, dataset)
    labels = list(result["probabilities"].keys())
    values = [result["probabilities"][k] for k in labels]
    df = pd.DataFrame({"class": labels, "probability": values})
    return (
        result["sentiment"],
        f"{result['confidence']:.1%}",
        gr.BarPlot(value=df, x="class", y="probability", title="Probabilities", y_lim=[0, 1]),
    )


def search_ui(query, sentiment, top_k):
    results = search(query, sentiment, top_k)
    if not results:
        return "No results found."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"**#{i}**  Score: `{r['score']:.3f}`  Sentiment: `{r['sentiment']}`")
        lines.append(f"> {r['text'][:200]}")
        lines.append("---")
    return "\n".join(lines)


with gr.Blocks(title="Sentiment & Search Engine") as demo:
    gr.Markdown(
        """
    # Sentiment & Search Engine
    Classify text sentiment and search documents with BM25.
    """
    )

    with gr.Tab("Predict"):
        with gr.Row():
            with gr.Column(scale=2):
                text_input = gr.Textbox(label="Text", placeholder="Enter text to classify...", lines=4)
                dataset_drop = gr.Dropdown(choices=["amazon", "sentiment140"], value="amazon", label="Dataset")
                submit_btn = gr.Button("Classify", variant="primary")
            with gr.Column(scale=1):
                sentiment_out = gr.Textbox(label="Sentiment")
                confidence_out = gr.Textbox(label="Confidence")
                prob_plot = gr.BarPlot(label="Class Probabilities")
        submit_btn.click(predict_ui, [text_input, dataset_drop], [sentiment_out, confidence_out, prob_plot])

    with gr.Tab("Search"):
        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(label="Query", placeholder="Enter search query...", lines=2)
                sentiment_filter = gr.Dropdown(
                    choices=["all", "positive", "negative", "neutral"], value="all", label="Sentiment Filter"
                )
                top_k_slider = gr.Slider(minimum=1, maximum=50, value=5, step=1, label="Top K")
                search_btn = gr.Button("Search", variant="primary")
            with gr.Column(scale=3):
                search_out = gr.Markdown(label="Results")
        search_btn.click(search_ui, [query_input, sentiment_filter, top_k_slider], search_out)

    with gr.Tab("Quick Compare"):
        gr.Markdown("See how the same text is classified by both datasets' models.")
        compare_text = gr.Textbox(label="Text", placeholder="Enter text to compare...", lines=3)
        compare_btn = gr.Button("Compare", variant="primary")
        with gr.Row():
            amazon_out = gr.JSON(label="Amazon Model")
            sent140_out = gr.JSON(label="Sentiment140 Model")
        compare_btn.click(
            lambda t: predict(t, "amazon"),
            compare_text,
            amazon_out,
        )
        compare_btn.click(
            lambda t: predict(t, "sentiment140"),
            compare_text,
            sent140_out,
        )

    gr.Markdown("---\nAPI docs at `/docs` · Health at `/health`")


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True, theme=gr.themes.Soft())
