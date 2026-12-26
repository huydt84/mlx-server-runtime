# MLX Air Benchmark Report

- Run: `transcription-vad-batched`
- Status: `succeeded`
- Suite: `transcription`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| transcription | transcription_8bit | transcribe_long_c1 | **end_to_end_latency (ms)** | 4 | 5510.554 | 5551.438 | 5313.000–5626.340 | 2.52% | 5728.055 |
| transcription | transcription_8bit | transcribe_long_c1 | audio_seconds_per_second (audio s/s) | 4 | 42.716 | 42.378 | 41.823–44.286 | 2.57% | — |
| transcription | transcription_8bit | transcribe_short_c1 | **end_to_end_latency (ms)** | 4 | 586.622 | 586.289 | 577.554–596.358 | 1.59% | 631.993 |
| transcription | transcription_8bit | transcribe_short_c1 | audio_seconds_per_second (audio s/s) | 4 | 23.034 | 23.046 | 22.654–23.392 | 1.59% | — |
| transcription | transcription_default | transcribe_long_c1 | **end_to_end_latency (ms)** | 4 | 5188.017 | 5192.101 | 4994.323–5373.543 | 4.10% | 5487.317 |
| transcription | transcription_default | transcribe_long_c1 | audio_seconds_per_second (audio s/s) | 4 | 45.390 | 45.352 | 43.784–47.074 | 4.06% | — |
| transcription | transcription_default | transcribe_short_c1 | **end_to_end_latency (ms)** | 4 | 610.873 | 612.415 | 589.225–629.436 | 2.79% | 635.307 |
| transcription | transcription_default | transcribe_short_c1 | audio_seconds_per_second (audio s/s) | 4 | 22.125 | 22.055 | 21.462–22.928 | 2.81% | — |
| transcription | transcription_sequential | transcribe_long_c1 | **end_to_end_latency (ms)** | 4 | 7878.895 | 7848.618 | 7790.144–8028.201 | 1.36% | 9055.531 |
| transcription | transcription_sequential | transcribe_long_c1 | audio_seconds_per_second (audio s/s) | 4 | 29.878 | 29.988 | 29.314–30.220 | 1.36% | — |
| transcription | transcription_sequential | transcribe_short_c1 | **end_to_end_latency (ms)** | 4 | 620.749 | 619.387 | 608.645–635.578 | 2.24% | 667.416 |
| transcription | transcription_sequential | transcribe_short_c1 | audio_seconds_per_second (audio s/s) | 4 | 21.767 | 21.811 | 21.251–22.193 | 2.24% | — |

## Transcription Accuracy

Word error rate against the synthesized transcript; lower is better. Distinct outputs counts different transcripts returned for the same audio input (1 means deterministic).

| model | runtime | workload | requests | reference words | word errors | WER | distinct outputs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| transcription | transcription_8bit | transcribe_long_c1 | 8 | 4948 | 128 | 2.59% | 1 |
| transcription | transcription_8bit | transcribe_short_c1 | 24 | 1020 | 0 | 0.00% | 1 |
| transcription | transcription_default | transcribe_long_c1 | 8 | 4948 | 128 | 2.59% | 1 |
| transcription | transcription_default | transcribe_short_c1 | 24 | 1020 | 0 | 0.00% | 1 |
| transcription | transcription_sequential | transcribe_long_c1 | 8 | 4948 | 229 | 4.63% | 4 |
| transcription | transcription_sequential | transcribe_short_c1 | 24 | 1020 | 0 | 0.00% | 1 |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | transcription | transcription_default | transcribe_short_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | transcription | transcription_default | transcribe_short_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | transcription | transcription_default | transcribe_long_c1 | 0 | sequential | 1 | 2 | 0 |
| 1 | transcription | transcription_default | transcribe_long_c1 | 1 | sequential | 1 | 2 | 0 |
| 1 | transcription | transcription_sequential | transcribe_short_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | transcription | transcription_sequential | transcribe_short_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | transcription | transcription_sequential | transcribe_long_c1 | 0 | sequential | 1 | 2 | 0 |
| 1 | transcription | transcription_sequential | transcribe_long_c1 | 1 | sequential | 1 | 2 | 0 |
| 1 | transcription | transcription_8bit | transcribe_short_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | transcription | transcription_8bit | transcribe_short_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | transcription | transcription_8bit | transcribe_long_c1 | 0 | sequential | 1 | 2 | 0 |
| 1 | transcription | transcription_8bit | transcribe_long_c1 | 1 | sequential | 1 | 2 | 0 |
| 2 | transcription | transcription_8bit | transcribe_short_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | transcription | transcription_8bit | transcribe_short_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | transcription | transcription_8bit | transcribe_long_c1 | 0 | sequential | 1 | 2 | 0 |
| 2 | transcription | transcription_8bit | transcribe_long_c1 | 1 | sequential | 1 | 2 | 0 |
| 2 | transcription | transcription_sequential | transcribe_short_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | transcription | transcription_sequential | transcribe_short_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | transcription | transcription_sequential | transcribe_long_c1 | 0 | sequential | 1 | 2 | 0 |
| 2 | transcription | transcription_sequential | transcribe_long_c1 | 1 | sequential | 1 | 2 | 0 |
| 2 | transcription | transcription_default | transcribe_short_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | transcription | transcription_default | transcribe_short_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | transcription | transcription_default | transcribe_long_c1 | 0 | sequential | 1 | 2 | 0 |
| 2 | transcription | transcription_default | transcribe_long_c1 | 1 | sequential | 1 | 2 | 0 |
