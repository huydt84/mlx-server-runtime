# 0019. Supertonic 3 for text-to-speech

- Status: Accepted
- Date: 2026-12-24

## Context

A text-to-speech instance has to read mail translations, analyses, and reply
drafts aloud in English, Vietnamese, and Japanese, with amounts, dates, and
times in them. Supertonic 3 covers 31 languages, but Supertone publishes it as
ONNX graphs, and `mlx-audio` has no model class for it. ONNX Runtime would be a
new dependency and would not use Metal through MLX.

`ambassadia/supertonic-3-mlx` holds the same weights as safetensors, with an
Apache-2.0 MLX port. Its text encoder differs from Supertone's graph, and
loading tolerated weights it did not use.

Listening for numbers cannot be automated exactly, so the choices below were
measured by transcribing synthesized clips with Whisper large-v3-turbo. Whisper
makes mistakes of its own; the counts compare settings, they are not error
rates of the voices.

- Digits left to the model were often misread: Japanese amounts and years in
  nearly every voice, five-digit English amounts in 5 of 10 voices. With
  numbers written out as words, 90 clips held one wrong number.
- Vietnamese at the supplier's speed of 1.05 stuttered and skipped words, with
  about 13% of characters wrong. In 28 clips with numbers across five voices,
  a number was wrong in 12 at speed 1.25, in 5 at 1.40, and in 1 at 1.55.
  Doubling the denoising steps did not help. At 1.55 the voices speak about
  four syllables a second.
- A 256 MiB MLX cache was as fast as a 1 GiB one and left the process at
  962 MB instead of 1,708 MB.

## Decision

- The networks live in the repository, adapted from the MLX port. No
  downloaded code runs, and no dependency is added.
- The text encoder follows Supertone's graph: its ConvNeXt blocks have a
  residual path, style attention has two heads and takes `tanh` of keys
  projected from the learned `style_key`, and the second attention layer adds
  to the input of the first. Weights load strictly, so a checkpoint with
  missing or extra tensors does not start.
- Synthesis takes 8 denoising steps, Supertone's default, instead of the port's
  5. The noise seed is fixed, so a request always returns the same speech.
- Numbers, percentages, amounts, dates, and times become words in English,
  Vietnamese, and Japanese before synthesis. English keeps small numbers and
  years, which the model reads well. Other languages keep their digits.
- Text is spoken in chunks of at most 300 characters, 120 for Japanese and
  Korean, and 90 for Vietnamese. Vietnamese runs at speed 1.55, all others at
  1.05. The request has no speed field.
- Without a `language`, only Japanese, Korean, and Vietnamese are recognized,
  by their letters. Other text gets the model's own "unknown" tag.
- Cancellation is checked between chunks, and a request whose cancel is already
  queued is not started.
- The worker's MLX cache is capped at 256 MiB for text-to-speech.

## Consequences

- A new Supertonic release with a changed graph needs a change here.
- Vietnamese stays weaker than English and Japanese, and some Japanese words
  get the wrong reading of a kanji. A caller that needs exact figures has to
  show the text as well.
- Correct number reading in another language needs its own number words.
- The weights carry the BigScience Open RAIL-M license. Its use restrictions
  extend to generated audio, and listeners must be told that the speech is
  machine-generated. The checkpoint is downloaded by the user and is not part
  of a release. The code notices ship inside the Python package.
- Revisit the pacing with each new checkpoint; it works around this one.

## Code

- `python/mlx_worker/supertonic/network.py` — `TextEncoder`,
  `SpeechPromptedEncoder`, `StyleAttention`: the corrected text encoder;
  `SupertonicNetworks`: strict loading.
- `python/mlx_worker/supertonic/engine.py` — `DENOISING_STEPS`, `NOISE_SEED`,
  `SupertonicEngine.synthesize`: steps, seed, and cancellation.
- `python/mlx_worker/supertonic/text.py` — `LANGUAGE_PACING`, `split_text`,
  `guess_language`: chunks, speed, and language.
- `python/mlx_worker/supertonic/number_words.py` — `spell_numbers`: numbers as
  words.
- `python/mlx_worker/speech_worker.py` — `SPEECH_CACHE_LIMIT_BYTES`, `_serve`:
  the cache cap and queued cancellation.
- `python/mlx_worker/supertonic/NOTICE` — origin and licenses.
