# Thrift Findr demo app

A local web app (Gradio) for the whole pipeline. You give it photos of a second-hand garment, pick its
category and optionally add close-ups of the brand label or care tag. It shows:

- the likely **brand** (top 3 of the nine houses) and **season** (top 3 of SS2014 to SS2018), and the year
  (the probabilities of its seasons added together)
- the **original retail price** (MSRP) with a likely range. This is the price head blended with the
  comparables' price, not the resale value.
- **comparable items**: the five most similar training-catalog products of the same category, with brand,
  season and price
- what the **label** says (EasyOCR): the text read, the brand it matches (a confident match overrides the
  image model), and any printed year or date code. A confident date sets the season and year, even outside
  SS2014-SS2018, if the code belongs to the final brand's house (Comme des Garcons and Junya Watanabe share
  one system); otherwise it is shown but not used.
- **what the model sees**: the centre square of each garment photo, which is all the model uses. Standard
  4:3 and 16:9 phone photos are fine as long as the garment is inside that square.
- **notes on the photos**: blurry, too dark or too bright, too small, or more than twice as long as wide,
  judged against the catalog photos the model was trained on (rough cut-offs, not tuned on our photos). Also
  a note when the top brand has low confidence, when the price head and the comparables disagree, or when
  no text can be read on the label photos.

## Run

From the repository root, once the setup in the main README is done:

```bash
.venv/bin/python app/app.py                      # http://127.0.0.1:7860
.venv/bin/python app/app.py --port 7861 --no-ocr
.venv/bin/python app/app.py --checkpoint outputs/checkpoints/fashiongen/heads_clip_vitb16.pt
THRIFTFINDR_DEVICE=cpu .venv/bin/python app/app.py   # keep it off a GPU that is busy training
```

By default the app serves the run with the best validation score among the frozen-CLIP heads
(`heads_clip_vitb16`) and the fine-tuned runs with the category input. Only complete runs count: a
checkpoint, exported scores of all splits (`scripts/export_predictions.py`), an entry in
`outputs/results/fashiongen/price_retrieval.json` (`scripts/price_retrieval.py`) and calibration
temperatures in `final_summary.json` (`scripts/make_final_assets.py`). A fine-tuned run without these
would run uncalibrated with default retrieval settings, which the report doesn't describe, so it is skipped
with a warning on the console and in the page footer, and the app falls back to the frozen-CLIP heads. With
`--checkpoint` the run is used as given; any setting it lacks falls back to a default and is listed in the
footer.

Start-up takes a few seconds with the frozen-CLIP heads: it loads CLIP plus the retrieval index of 13.5k
training photos. A fine-tuned checkpoint (about 340 MB, with the encoder) takes longer to load. A
prediction takes about a second on a laptop CPU. The first label photo also loads EasyOCR, which downloads
its models (about 100 MB) the first time.

The footer of the page shows the run, how it was chosen, and every setting with its source: calibration
temperatures from `final_summary.json`, and the retrieval embedding, k, head weight and range scale from
`price_retrieval.json` (or "default").

The examples under the inputs are the five Fashion-Gen test photos in `samples/raw/` (not committed). The
app hides them if they are missing.

## Don't deploy it publicly

The comparables are **Fashion-Gen training images** (SSENSE catalog photos). Fashion-Gen is licensed for
non-commercial research only, so the app is fine for a local demo or a class presentation, but it must not
be hosted publicly with these images. That rules out a Hugging Face Space and a long-lived `--share` link.
`--share` creates a temporary public URL and prints a warning for this reason. A public version would
need comparables we are allowed to show, e.g. our own photos, or text-only comparables without images.

Photos uploaded to the app stay on your machine, in Gradio's temporary folder.
