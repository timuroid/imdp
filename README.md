# Corporate AI-platform discrete-event simulation (SimPy)

Модель: контур обработки запросов корпоративной AI-платформы с обязательной DLP-проверкой и единым выходом во внешний LLM через LLM-proxy/DMZ.
Ключевой KPI: **TTFT (time-to-first-token)**, SLA: **TTFT ≤ 60 секунд**.

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Как воспроизвести сценарии 1..N одной командой

Из корня проекта:

```bash
python -m src.experiments --out results --seed 42 --replications 3 --save_requests
```

## Где лежат результаты

- `results/summary.csv` — сводная таблица по сценариям
- `results/plots/` — графики (.png)
- (опционально) `results/requests_<scenario>.csv` — детальные записи по заявкам (для приложений/проверок)

## Какие графики строятся

Все рисунки сохраняются в `results/plots/`:

- `ttft_boxplot.png` — boxplot распределения TTFT по сценариям
- `ttft_ecdf.png` — ECDF/CDF TTFT по сценариям (линии)
- `ttft_p95_p99.png` — p95 и p99 TTFT по сценариям
- `sla_share.png` — доля запросов с TTFT ≤ 60 сек (SLA)
- `utilization.png` — загрузка ресурсов (Parser/DLP/Moderation/LLM)
- `avg_waits.png` — среднее ожидание в очередях по этапам
- `verdict_shares.png` — доли DLP-вердиктов (Allowed/Quarantined/Forbidden), stacked bar
- `throughput_rpm.png` — throughput по сценариям (запросов/мин, total vs success)

## Что можно менять

Сценарии задаются в `src/experiments.py` (функция `scenarios()`):
- нагрузка `ArrivalProfile(base_lambda=...)`
- capacities: `parser_workers`, `dlp_workers`, `moderation_workers`, `llm_requesters`
- доля файлов `p_has_file`
- вероятности вердиктов `VerdictParams(...)`
- параметры распределений времени в `ServiceParams` (файл `src/simulation.py`)
