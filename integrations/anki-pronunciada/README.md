# Pronunciada for Anki

Say the sentence on a card and see how each word scored. During review press `Ctrl+Shift+P` (or
right-click the card, "Check my pronunciation"), read the card aloud and stop the recording. The
words appear under the card with a score each, green for good, amber for doubtful, red for wrong.

The recording is scored on your computer. Nothing is sent to the internet.

Languages: German, English, Spanish, French, Italian, Japanese, Korean, Portuguese, Russian, Mandarin.

## Setup

1. Install the Pronunciada program once (Python 3.10 or newer):

   ```bash
   pip install pronunciada
   ```

   The first check downloads its 52 MB model.
2. Install this add-on in Anki (Tools, Add-ons).
3. In Tools, Add-ons, select the add-on and open Config. Set `language`, or a language per deck in
   `languages`, for example `{"Japanese": "ja", "Spanish": "es"}`. Set `field` to the name of the
   field that holds the sentence if it is not the first one.

The add-on starts `pronunciada serve` in the background the first time you use it and stops it when
you close Anki. If it cannot find the program, put its full path in `command`.

## What it reads

The text of the configured field with formatting, sound tags and cloze marks removed. It expects
you to read that text once, start to end. A card with one word works, but single words are scored
less reliably than sentences.

## Build the add-on file

```bash
cd integrations/anki-pronunciada/pronunciada_anki && zip -r ../pronunciada.ankiaddon . -x "__pycache__/*" -x "meta.json"
```

## Tested

Anki 26.11 on macOS: the add-on loads, starts the scorer, scores a recording against a card and
shows the result, and reports an unreadable recording as an error. Windows and Linux are untested.
