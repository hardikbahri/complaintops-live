# ComplaintOps Live

A daily check on whether the world my [ComplaintOps](https://github.com/hardikbahri/complaintops) complaint-triage model was trained on still looks like the world it would serve.

ComplaintOps classifies US consumer financial complaints into 24 product + issue classes (DistilBERT + LoRA, int8 ONNX, [on Hugging Face](https://huggingface.co/hb-007/complaintops-distilbert-lora-onnx)). Background in the article: [My LLM was confident 99% of the time. It was right 39% of the time.](https://medium.com/@hardik.bahri/my-llm-was-confident-99-of-the-time-it-was-right-39-of-the-time-84c6fc2e34f3)

Every morning a GitHub Actions job:

1. counts the complaints the CFPB received 15 days earlier (late publications have landed by then), by product and issue, from the [public complaint API](https://cfpb.github.io/api/ccdb/),
2. maps every product + issue onto the model's 24 classes, with the same mapping used in training and the class list read from the model's `classes.json`,
3. measures **coverage** (share of complaints the model has a class for) and **label drift** (PSI of the class mix against a 28-day reference window),
4. commits the day's counts, a short report and this dashboard.

Why labels and not predictions: the CFPB has stopped publishing complaint narratives in its public data, so there is no new text to run the model on. The product and issue the consumer picks are still published, and they are exactly what the model predicts. A drop in coverage means new kinds of complaints the model can't name; a rising PSI means the class mix (and the priors behind the model's calibration offsets) has moved, which is the signal to re-check thresholds or retrain.

Reports below are generated automatically by the daily job.

## Dashboard

<!-- LIVE:START -->
**Last run:** 2027-01-01 | **Latest receipt date checked:** 2026-12-17 | **Status:** OK

Reference window: complaints received 2026-09-29 to 2026-10-26 (677,358 complaints, 98.2% covered by the model's classes).

![Trend](reports/trend.png)

| Received | Complaints | Coverage | PSI class mix | Largest class | Status |
| --- | --- | --- | --- | --- | --- |
| [2026-12-17](reports/2026-12-17.md) | 28,594 | 97.7% | 0.006 | Credit reporting / Dispute, accuracy or use of report (91.8%) | OK |
| [2026-12-16](reports/2026-12-16.md) | 27,960 | 98.2% | 0.005 | Credit reporting / Dispute, accuracy or use of report (92.8%) | OK |
| [2026-12-15](reports/2026-12-15.md) | 28,401 | 98.6% | 0.007 | Credit reporting / Dispute, accuracy or use of report (93.4%) | OK |
| [2026-12-14](reports/2026-12-14.md) | 22,481 | 98.2% | 0.009 | Credit reporting / Dispute, accuracy or use of report (93.7%) | OK |
| [2026-12-13](reports/2026-12-13.md) | 6,488 | 94.3% | 0.059 | Credit reporting / Dispute, accuracy or use of report (87.0%) | OK |
| [2026-12-12](reports/2026-12-12.md) | 14,330 | 97.9% | 0.007 | Credit reporting / Dispute, accuracy or use of report (92.2%) | OK |
| [2026-12-11](reports/2026-12-11.md) | 29,510 | 98.0% | 0.005 | Credit reporting / Dispute, accuracy or use of report (92.3%) | OK |
<!-- LIVE:END -->

## Daily model evaluation

The CFPB data no longer has complaint text, so the model is also checked another way: every day the published int8
ONNX model classifies 500 complaints sampled (seeded by the date) from the held-out test split, the newest 15% of the
ComplaintOps data that the model never trained on. This catches a broken model upload, a tokenizer mismatch or a slow
runtime within a day, and tracks CPU latency on a standard GitHub runner.

<!-- EVAL:START -->
**Latest (2027-01-01):** 500 held-out complaints, accuracy 80.4%, answered automatically 66.2% at 93.7% accuracy, 49.0 ms per request (p50, CPU).

![Evaluation trend](reports/eval_trend.png)

| Date | Accuracy | Auto-answered | Accuracy (auto) | p50 ms |
| --- | --- | --- | --- | --- |
| [2027-01-01](reports/eval/2027-01-01.md) | 80.4% | 66.2% | 93.7% | 49.0 |
| [2026-12-31](reports/eval/2026-12-31.md) | 84.4% | 73.4% | 94.3% | 14.6 |
| [2026-12-30](reports/eval/2026-12-30.md) | 82.2% | 75.2% | 93.1% | 18.8 |
| [2026-12-29](reports/eval/2026-12-29.md) | 86.0% | 72.8% | 95.3% | 25.3 |
| [2026-12-28](reports/eval/2026-12-28.md) | 82.6% | 70.2% | 95.4% | 29.3 |
| [2026-12-27](reports/eval/2026-12-27.md) | 82.2% | 69.4% | 94.8% | 67.7 |
| [2026-12-26](reports/eval/2026-12-26.md) | 84.0% | 73.2% | 94.0% | 61.7 |
<!-- EVAL:END -->

## Status rules

| Status | Meaning |
| --- | --- |
| OK | PSI below 0.10 and coverage within 5 points of the reference window |
| WATCH | PSI 0.10 to 0.25, or coverage 5 to 10 points below reference |
| ALERT | PSI above 0.25, or coverage more than 10 points below reference |
| LOW VOLUME | fewer than 200 complaints that day |

## Layout

- `monitor/run.py`: the daily job
- `monitor/labels.py`: maps CFPB product and issue to the model's classes (same mapping as training)
- `data/daily/`: one CSV per receipt date (product, issue, model class, complaint count)
- `reports/`: one markdown report per receipt date, plus `trend.png`
- `history.csv`: one row per receipt date
- `monitor/evaluate.py`, `eval_history.csv`, `reports/eval/`: the daily model evaluation
- `data/eval/test.jsonl.gz`: the held-out test split (CFPB public complaints, already redacted by the CFPB)
- `state/baseline.json`: the frozen reference window

Run it yourself: `pip install -r requirements.txt && python -m monitor.run`
