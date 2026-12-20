import json
import math
import os
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

type Result = tuple[dict[str, float] | None, str]


def predict(image: Image.Image | None, api_url: str, classes: list[str]) -> Result:
    if image is None:
        return None, "Выберите изображение PNG или JPEG."
    with BytesIO() as buffer:
        image.convert("RGB").save(buffer, format="PNG")
        try:
            response = httpx.post(
                f"{api_url.rstrip('/')}/predict",
                files={"file": ("image.png", buffer.getvalue(), "image/png")},
                timeout=10,
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            return None, "Сервис не ответил за 10 секунд. Попробуйте ещё раз."
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in (400, 413, 415, 422):
                return None, "Сервис отклонил изображение. Выберите другой PNG или JPEG."
            return None, f"Ошибка сервиса (HTTP {status}). Попробуйте позже."
        except httpx.RequestError:
            return None, "Сервис распознавания недоступен. Попробуйте позже."

    try:
        data = response.json()
        name, version = data["model_name"], data["model_version"]
        scores = data["probabilities"]
        if (
            not all(isinstance(x, str) and x.strip() for x in (name, version))
            or not isinstance(scores, list)
            or len(scores) != len(classes)
            or not all(type(p) in (float, int) and 0 <= p <= 1 for p in scores)
            or not math.isclose(sum(scores), 1, abs_tol=1e-6)
        ):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return None, "Сервис вернул некорректный результат. Попробуйте позже."

    ranked = sorted(zip(classes, scores, strict=True), key=lambda item: item[1], reverse=True)
    return dict(ranked[:5]), f"Модель {name} · версия {version}"


def main() -> None:
    import gradio as gr

    api_url = os.environ["DEMO_API_URL"]
    classes = json.loads(Path("classes.json").read_text())
    examples = [[str(path)] for path in sorted(Path("examples").glob("*.png"))]

    def classify(image: Image.Image | None) -> Result:
        return predict(image, api_url, classes)

    with gr.Blocks(title="CIFAR-10 · Распознавание изображений") as demo:
        gr.Markdown(
            "# Что на картинке?\n"
            "Свёрточная сеть обучена на CIFAR-10. Она видит изображение размером 32 × 32 "
            "пикселя и выбирает один из десяти классов, даже если на фото другой объект.\n\n"
            f"**Классы** · {', '.join(classes)}"
        )
        with gr.Row():
            with gr.Column():
                source = gr.Image(
                    type="pil",
                    sources=["upload"],
                    format="png",
                    label="Изображение · PNG или JPEG",
                    height=300,
                )
                submit = gr.Button("Распознать", variant="primary")
            with gr.Column():
                ranking = gr.Label(label="Топ-5 классов", num_top_classes=5)
                status = gr.Textbox(label="Результат", interactive=False)
        outputs = [ranking, status]
        submit.click(classify, inputs=source, outputs=outputs)
        source.input(lambda: (None, ""), outputs=outputs, queue=False)
        gr.Examples(
            examples=examples,
            inputs=source,
            outputs=outputs,
            fn=classify,
            run_on_click=True,
            cache_examples=False,
            label="Примеры из тестовой выборки · нажмите для распознавания",
        )
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
