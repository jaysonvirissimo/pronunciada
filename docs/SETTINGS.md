# Settings

Pronunciada needs no configuration. These environment variables are the supported ones; each is read
when a `Scorer` is created or a recording is scored.

| Variable | Default | What it does |
|---|---|---|
| `PRONUNCIADA_CACHE` | `~/.cache/pronunciada` | Folder for the downloaded speech model. |
| `PRONUNCIADA_PRECISION` | `q4` | Model file when `precision=` is not given: `q4` (52 MB), `fp32` (the full 260 MB model) or `fp16`. |
| `PRONUNCIADA_MAX_AUDIO_S` | `120` | Longest recording accepted, in seconds. Memory grows quickly with length: about 1 GB at 10 s and 7 GB at 3 minutes. `0` removes the limit. |
| `PRONUNCIADA_CARRIER` | unset | `1` extends the lone-word fix from French to English, German, Spanish, Italian, Russian, Japanese and Mandarin ([results/shortword_carriers.md](../results/shortword_carriers.md)); `0` turns it off everywhere. |
| `PRONUNCIADA_NOT_HEARD` | on | `0` turns off the rule that scores a recording with no speech as 0 ([AUDIO_CHECK.md](AUDIO_CHECK.md)). |
| `PRONUNCIADA_WORD_LONE` | on | `0` scores a single-word prompt with the sentence-trained word model, as before 1.3 ([results/shortword_lone.md](../results/shortword_lone.md)). |
| `PRONUNCIADA_SOUND_LONE` | on | `0` scores the sounds of a single-word prompt with the sentence-trained sound model, as before 1.3.1 ([results/shortword_sounds.md](../results/shortword_sounds.md)). |
| `PRONUNCIADA_TONE_ISOLATED` | on | `0` turns off the tone model for one-syllable Mandarin prompts. |
| `PRONUNCIADA_PERMISSIVE` | unset | `1` uses the Korean and Mandarin aspiration model trained without share-alike data ([LICENSING.md](LICENSING.md)). |
| `PRONUNCIADA_KEEP_DOWNLOAD` | unset | `1` keeps the downloaded model file next to the prepared copy (twice the disk space). |

A value that is not a number where a number is expected is an error that names the variable.

Other `PRONUNCIADA_*` variables appear in the source and in the pages under `results/`. They switch
single parts of the scorer on or off so that a benchmark can be repeated with and without a change.
They are not part of the supported interface and can change or disappear in any release. The
published figures were all measured with them unset.

## Threads and processes

- One `Scorer` can be used from several threads. Calls give the same results as one after the other.
  They do not run faster in parallel than ONNX Runtime's own threads allow, so for throughput use one
  process per CPU group and set `threads=`.
- `pronunciada.score(...)` keeps one `Scorer` per language and set of options, and is safe to call
  from several threads.
- The bundled server scores one request at a time ([SERVER.md](SERVER.md)).
- Several processes can start at once with an empty model folder: each downloads to its own temporary
  file.

## A model folder that cannot be written

On first use the scorer saves a prepared copy of the model next to the download. When the folder is
read-only it prepares that copy in memory instead. The scores are identical; loading takes a little
longer and briefly holds the model twice. The model file itself must already be there
([SERVER.md](SERVER.md#the-model-file-offline-machines-and-containers)).
