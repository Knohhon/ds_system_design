import argparse
import asyncio
import csv
import platform
import random
import subprocess
from dataclasses import astuple, dataclass
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np
import yaml  # type: ignore[import-untyped]

from ds_project.serving.config import Config, parser, read_config, test_data
from ds_project.serving.verify import prediction

type Sample = tuple[str, bytes]


@dataclass
class Measurement:
    workers: int
    request_id: int
    image_id: str
    latency_ms: float
    status_code: int | None
    success: bool
    error: str


async def phase(
    api: httpx.AsyncClient, workers: int, samples: list[Sample], model: Config, classes: list[str]
) -> tuple[list[Measurement], float]:
    queue = enumerate(samples, 1)
    results = []
    ready = asyncio.Barrier(workers + 1)

    async def worker() -> None:
        await ready.wait()
        for request_id, (image_id, data) in queue:
            status = None
            error = ""
            start = perf_counter()
            try:
                response = await api.post(
                    "/predict", files={"file": (image_id + ".png", data, "image/png")}
                )
                duration = perf_counter() - start
                status = response.status_code
                prediction(response, model, classes)
            except httpx.RequestError as exc:
                duration = perf_counter() - start
                error = type(exc).__name__ + ": " + str(exc)
            except (httpx.HTTPStatusError, ValueError, TypeError, KeyError, IndexError) as exc:
                error = type(exc).__name__ + ": " + str(exc)
            results.append(
                Measurement(
                    workers, request_id, image_id, duration * 1000, status, not error, error
                )
            )

    tasks = [asyncio.create_task(worker()) for _ in range(workers)]
    await asyncio.sleep(0)  # Let all workers reach the barrier before timing.
    start = perf_counter()
    await ready.wait()
    await asyncio.gather(*tasks)
    return results, perf_counter() - start


def command(*args: str) -> str:
    try:
        return subprocess.check_output(
            args, stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "нет данных"


def conditions(args: argparse.Namespace, config: Config) -> str:
    if platform.system() == "Darwin":
        cpu = command("sysctl", "-n", "machdep.cpu.brand_string")
        cores = command("sysctl", "-n", "hw.physicalcpu")
    else:
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.machine(),
        )
        topology = command("lscpu", "-p=SOCKET,CORE")
        cores = (
            str(len({row for row in topology.splitlines() if not row.startswith("#")}))
            if topology != "нет данных"
            else topology
        )
    triton = config["triton"]
    image = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["triton"]["image"]
    docker = command("docker", "info", "--format", "{{.Architecture}}, {{.NCPU}} CPU")
    arch = command("docker", "image", "inspect", image, "--format", "{{.Architecture}}")
    machine = {"x86_64": "amd64", "aarch64": "arm64"}.get(
        docker.split(",")[0], docker.split(",")[0]
    )
    emulation = "не определена"
    if "нет данных" not in (arch, machine):
        emulation = "нет" if machine == arch else "да"
    location = (
        "на машине клиента"
        if httpx.URL(args.url).host in ("127.0.0.1", "localhost")
        else "по адресу " + args.url
    )
    return f"""# Нагрузочный тест POST /predict

Клиент — {platform.platform()}, {cpu}, физических ядер — {cores}.
Сервис {location}. Docker — {docker}, архитектура образа — {arch}.
Эмуляция архитектуры — {emulation}.
Triton `{image}`, CPU instances — {triton["instance_count"]},
max_batch_size — {triton["max_batch_size"]},
dynamic batching до {triton["max_queue_delay_microseconds"]} мкс.
На уровень — {args.requests} запросов после {args.warmup} прогревочных, seed — {args.seed}.
Задержки и RPS учитывают только успешные запросы. RPS рассчитан за всё время измерения.

| Workers | Запросов | Ошибок | RPS | Среднее, мс | Медиана, мс | p90, мс | p95, мс |
|---|---:|---:|---:|---:|---:|---:|---:|"""


def conclusions(scores: list[tuple[int, float, float]]) -> str:
    if not scores:
        return "Успешных ответов нет. Оценить насыщение нельзя. Ошибки указаны в CSV."
    first, last = scores[0], scores[-1]
    text = (
        f"При {first[0]} и {last[0]} workers получено {first[1]:.2f} и {last[1]:.2f} RPS. "
        f"Средняя задержка составила {first[2]:.2f} и {last[2]:.2f} мс. "
    )
    if len(scores) < 2:
        return text + "Для оценки насыщения нужно несколько уровней нагрузки."
    peak = max(scores, key=lambda s: s[1])
    if peak == last:
        return (
            text + "Максимум RPS на последнем уровне. Данных для вывода о насыщении недостаточно."
        )
    return text + (
        f"После {peak[0]} workers пик RPS не превышен. "
        "Возможная причина — конкуренция за CPU и ожидание свободного экземпляра модели."
    )


async def main() -> None:
    cli = parser()
    cli.add_argument("--workers", nargs="+", type=int, default=[1, 2, 5, 10])
    cli.add_argument("--requests", type=int, default=1000)
    cli.add_argument("--warmup", type=int, default=50)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if args.requests < 1000 or args.warmup < 0 or min(args.workers) < 1:
        cli.error("Expected requests >= 1000, warmup >= 0 and workers >= 1")
    config = read_config(args.config)
    model = config["model"]
    directory, classes, records = test_data(model)
    selected = random.Random(args.seed).choices(records, k=args.warmup + args.requests)
    samples = [(r["image_id"], (directory / r["file_name"]).read_bytes()) for r in selected]
    warmup, measured = samples[: args.warmup], samples[args.warmup :]
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    lines = [conditions(args, config)]
    scores = []
    with (reports / "load_test.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(Measurement.__annotations__)
        for workers in args.workers:
            limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
            async with httpx.AsyncClient(base_url=args.url, timeout=15, limits=limits) as api:
                await phase(api, workers, warmup, model, classes)
                rows, elapsed = await phase(api, workers, measured, model, classes)
            writer.writerows(astuple(row) for row in rows)
            times = [r.latency_ms for r in rows if r.success]
            rps = len(times) / elapsed
            latency = "— | — | — | —"
            if times:
                mean = float(np.mean(times))
                scores.append((workers, rps, mean))
                latency = " | ".join(
                    f"{v:.2f}" for v in [mean, *np.percentile(times, [50, 90, 95])]
                )
            lines.append(
                f"| {workers} | {len(rows)} | {len(rows) - len(times)} | {rps:.2f} | {latency} |"
            )
            print(lines[-1])
    lines.extend(["", "## Выводы", "", conclusions(scores), ""])
    (reports / "load_test.md").write_text("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
