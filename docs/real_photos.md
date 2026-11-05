# Photographing thrift-store finds for the real-photo test set

The model has only seen SSENSE catalog photos: the whole garment, centred, on a white background, sharp
and evenly lit. Our own photos test how well it carries over to real second-hand garments, so they need to
be photographed **consistently** and labelled **carefully**. This guide covers what to shoot, how to name
the files, how to fill in the labels CSV, and how to keep the photos private.

## What to shoot for each item

| # | Photo | `photo_type` | Required? |
|---|---|---|---|
| 1 | The **whole garment from the front**, flat or on a hanger, on a plain light background | `garment` | yes |
| 2 | The back, or a second angle | `garment` | optional (more views help) |
| 3 | A close-up of the **brand label** (neck or waist label) | `label` | yes, if there is one |
| 4 | A close-up of the **care tag**, including any style number, date code or year | `care_tag` | yes, if there is one |

- **Background.** Use a white sheet, a light wall or a door. Avoid patterned bedding, other clothes and
  clutter in the frame.
- **Framing.** The model sees only the centre square of the photo, so keep the whole garment inside the
  middle square with a little margin, or crop the photo to a square. Fill that square: don't shoot a small
  shirt from across the room. Shoot straight on, not from an angle.
- **No people.** Prefer flat-lay or a hanger. If someone wears it, crop to the garment so no face is visible.
- **Light.** Use daylight near a window or a bright room. Turn the flash off: it causes glare on labels and
  flattens colours. Avoid strong shadows across the garment.
- **Sharpness.** Hold the phone still and tap the label to focus. Take two shots of each label and keep the
  sharper one. Flatten curled labels with a finger, out of the way of the text.
- **Labels.** Fill the frame with the label, and make sure all the text is readable on your screen. Small
  print matters: Comme des Garçons care tags often print the year (e.g. "AD2016"), and other houses print
  style numbers that encode the season. Photograph both sides of a care tag if both have print.
- **Resolution and format.** Use the phone's normal camera, not a screenshot or a messaging-app copy.
  Images under 224 px on the short side are flagged as too small. Save JPEG (or PNG), not HEIC, which our
  image library can't open. On an iPhone, set Settings > Camera > Formats to "Most Compatible", or export
  the photos as JPEG.

The evaluation script (and the demo app) checks every garment photo against the catalog photos and prints a
note if it is blurry, too dark, washed out or too small. **Retake** any photo flagged blurry, dark, washed out
or small. Standard phone photos (4:3 or 16:9, portrait or landscape) are fine: the model uses their centre
square, which the app shows under "What the model sees" and `report.html` outlines in orange, so check that
the garment is inside it. Only photos more than twice as long as wide get a note to crop them. These are
rough cut-offs taken from the training photos, not measured on our photos. Label photos are not checked
this way (OCR reads them at a much higher resolution); instead you get a note if no text at all could be
read on them.

## How many

- Aim for **at least 20 items per brand** where possible. With fewer, a brand's accuracy is too noisy to
  report on its own (one item is 5 points).
- Spread the items over eras if you can: the image model only knows SS2014-SS2018, so items from other
  years test the label reading (date codes), not the image model. A confident date decoded from the label
  sets the final season and year, even outside SS2014-SS2018, but only when the code belongs to the final
  brand's house (Comme des Garcons and Junya Watanabe share one system).
- Items from **other brands** are also useful. They are reported separately and show whether the model
  sounds less sure on brands it doesn't know. Label them with their real brand name.

## Files and the labels CSV

Put the photos in `data/real/images/` and the labels in `data/real/labels.csv` (start from
`configs/real_photos_template.csv` and **delete its example rows**). Name the files
`<item_id>_<what>.jpg`, e.g. `cdg-014_front.jpg`, `cdg-014_label.jpg`, `cdg-014_care.jpg`. Use short,
unique item ids, e.g. a brand prefix plus a number.

There is **one row per photo**. The item columns (category to notes) only need filling on one of an item's
rows, usually the first. Only `item_id`, `file` and `photo_type` are required columns; header case and
spaces don't matter (`Item ID` is fine), and a CSV exported from Excel or Google Sheets works as is.

| Column | What to write |
|---|---|
| `item_id` | the same id on every photo of one garment |
| `file` | the file name inside `data/real/images/` |
| `photo_type` | `garment`, `label` or `care_tag` |
| `category` | one of the 11 Fashion-Gen categories: `DRESSES`, `JACKETS & COATS`, `JEANS`, `JUMPSUITS`, `PANTS`, `SHIRTS`, `SHORTS`, `SKIRTS`, `SUITS & BLAZERS`, `SWEATERS`, `TOPS` (any letter case). Common names (jacket, T-shirt, hoodie, ...) are mapped to one of them, and each mapping is listed in the output; check it. |
| `brand` | the house: `Comme des Garcons`, `Helmut Lang`, `Issey Miyake`, `Junya Watanabe`, `Maison Margiela`, `Prada`, `Raf Simons`, `Undercover`, `Yohji Yamamoto`. Sub-lines go under their house, as in Fashion-Gen: CDG Homme Plus, Play, Shirt, Girl and Tricot are Comme des Garcons, MM6 is Maison Margiela, Pleats Please and Homme Plissé are Issey Miyake. Junya Watanabe is its own class although CDG makes it. Write the sub-line in `notes`. Any other brand: its real name. |
| `season` | `SS2016` or `FW2016` if known, else blank (`AW16`, `FW16`, `Fall/Winter 2016` are read too) |
| `year` | the collection year if known (FW2016 means 2016), else blank |
| `price_paid` | what we paid, in USD (`45`, `$45` and `45 USD` all work; convert other currencies first) |
| `resale_price` | what the same or a very similar item sold for second-hand, in USD, e.g. a sold listing on Grailed or eBay found by hand; blank if none |
| `source` | where it came from, e.g. "thrift store", "consignment", "Grailed listing" |
| `notes` | anything useful: sub-line, how the season was found, condition |

**Ground truth must not come from the model.** Take the brand from the label, and the season and year from
the care tag's date code, the original retail listing, or a reliable archive source. Write down how you
know in `notes`. If a field is uncertain, leave it blank rather than guessing. The metrics skip blank
fields. The price the model predicts is the original **retail price** (MSRP), so `resale_price` is not its
target. The script reports the resale/MSRP ratio, how well the estimate ranks items by resale price, and the
error and range coverage after rescaling the estimate by that ratio (leave-one-out), not only the raw error.

## Run the evaluation

```bash
THRIFTFINDR_DEVICE=cpu .venv/bin/python scripts/eval_real.py --limit 5     # quick check on 5 items
THRIFTFINDR_DEVICE=cpu .venv/bin/python scripts/eval_real.py               # everything
.venv/bin/python scripts/eval_real.py --no-ocr                             # image model only
```

The script uses the same model as the demo app: the fine-tuned run with the category input once its
retrieval settings and calibration temperatures exist, else the frozen-CLIP heads (`--checkpoint PATH` to
choose). It prints at the start which settings fall back to a default; numbers from such a run don't match
the pipeline the report describes.

Outputs, in `outputs/real/`:

- `predictions.csv`: one row per item
- `metrics.json`: the model and every setting it used, each with its source; brand accuracy and top-3 from
  the image alone and with OCR, season and year accuracy (exact, and within one year; the final answer uses a
  confident label date), and price error against `resale_price` with the resale/MSRP ratio; the problems and
  notes on the CSV
- `report.html`: the model's settings, then one card per item with its photos, predictions vs truth, the
  label reading and the comparables

Every item is checked field by field before the model runs, and everything found is printed and listed in
`metrics.json` and `report.html`:

- A photo that is missing, can't be opened (e.g. HEIC) or has an unknown `photo_type` is skipped; the item is
  still evaluated from its other photos. An item with no usable garment photo is skipped.
- An item without a category, or with one that can't be mapped, is skipped.
- A value that can't be read (a price that isn't a USD amount, a season or year in another format, a season
  that contradicts the year) is left blank, so that field drops out of the metrics; the rest of the item is
  evaluated.
- Spellings that were normalized (AW16 -> FW2016, CDG or MM6 -> their house, jacket -> JACKETS & COATS)
  are listed as notes, and a brand that is close to one of the nine houses but not mapped (a likely typo) is
  noted. Check these.
- A row without an `item_id` or `file` is skipped and listed; fully blank rows are ignored.

## Privacy

- `data/` and `outputs/real/` are git-ignored. **Never commit the photos, the CSV or the report**, and
  don't upload them anywhere public. `report.html` also embeds Fashion-Gen training images, which are for
  research only.
- No faces or other people, no receipts with card numbers, no addresses on mail in the background.
- Turn off location tagging for these photos, or strip it before copying them to the laptop (iPhone: the
  share sheet's Options > Location off).
- Ask before photographing inside a store, and keep other shoppers out of the frame.
