# Ketab OCR – Persian OCR for printed books

[![PyPI](https://img.shields.io/pypi/v/ketab-ocr)](https://pypi.org/project/ketab-ocr/)
[![Downloads](https://static.pepy.tech/badge/ketab-ocr)](https://pepy.tech/project/ketab-ocr)
[![Monthly downloads](https://img.shields.io/pypi/dm/ketab-ocr)](https://pypistats.org/packages/ketab-ocr)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-models-yellow)](https://huggingface.co/iw4p/ketab-ocr)

**Models and benchmarks:** [huggingface.co/iw4p/ketab-ocr](https://huggingface.co/iw4p/ketab-ocr) · **Package:** [pypi.org/project/ketab-ocr](https://pypi.org/project/ketab-ocr/)

**The most accurate open-source Persian OCR model, measured against the printed page.** Ketab OCR turns a scanned
Persian book (PDF or page images) into an EPUB, a Word document, Markdown and a searchable PDF. It can also read
single text lines.

- **Small and local:** the reader has 5.6 M parameters and runs on a laptop CPU. All models are ONNX, so a plain
  `pip install` brings no PyTorch or Paddle.
- **Whole books:** it keeps the reading order, headings, footnotes, poetry couplets, tables, pictures with
  captions, code blocks and the table of contents. Running headers, page numbers and scanner stamps are left out.
- **As printed:** the text copies the page, including its spacing, joined words and vowel marks.

```bash
pip install ketab-ocr
```

## Books

```bash
ketab-ocr book.pdf -o out/            # out/book.epub, book.docx, book.md, book.html, searchable.pdf
ketab-ocr book.pdf --pages 1-20       # some pages only
ketab-ocr page1.png page2.png --page  # page images
```

```python
from ketab_ocr.book import convert

result = convert("book.pdf", "out/", title="My book")
print(result.epub, result.docx, result.markdown, result.searchable_pdf)
for page in result.pages:  # every line with its box, role and text
    print(page.name, [(line.role, line.text) for line in page.lines][:3])
```

A born-digital PDF keeps its own text layer; the searchable PDF is written only when some pages are scans.

## Lines

```python
from ketab_ocr import KetabOCR

ocr = KetabOCR.from_hub()  # downloads the reader (v9, default) and the line finder once
print(ocr.read("line.png"))  # a path, a PIL image or a numpy array
print(ocr.read_many(["line1.png", "line2.png"]))
```

The image can be a screenshot, a phone photo or a cut-out from a form: the reader finds the text in it, frames it the
way it was trained, turns light text on a dark background around, and evens out shading and faint print. An image with
several lines one above the other is read line by line (lines joined with `"\n"`; `split=False` reads it as one line),
also when the lines touch: the line finder (`book/lines.onnx`, 4.8 MB) tells them apart.
`crop=False` reads the image exactly as given.

```bash
ketab-ocr line.png
```

## Accuracy

All scores are character error rates in %; lower is better. They are scored against the printed page, which is our
source of truth (see [why](#why-the-printed-page)). Full tables and how each test was run are on the
[model page](https://huggingface.co/iw4p/ketab-ocr#benchmarks).

**OCR models**

| | Arshasb | IDPL-PFOD | scanned books¹ | OpenITI, checked against the page² |
|---|---|---|---|---|
| **Ketab OCR** | **0.08** (v3) · 0.09 (v9) | **3.65** | **0.65** (v7) · 0.68 (v9) | **3.98** (v8) · 4.30 (v9) |
| ParisaOCR | 0.48 | 5.47 | – | 5.27 |
| Microscopy | 0.38 | 5.26 | 1.88 | 6.07 |
| Surya 2 | – | – | – | 6.15 |
| Tesseract (fas) | 1.36 | 16.22 | – | – |

**Large vision-language models** (billions of parameters, on a GPU)

| | scanned books¹ | whole pages³ | OpenITI, checked against the page² |
|---|---|---|---|
| **Ketab OCR** (5.6 M, CPU) | **0.68** | **7.0** | **4.30** |
| Qwen3-VL Persian OCR | 1.91 | – | 4.78 |
| PaddleOCR-VL 1.6 | – | 20.7 | – |

¹ 810 lines from scanned books never used in training, scored against the same book's EPUB.
² 39 classical lines hand-checked against the image: 31 of the 39 official labels differ from the page.
³ Page error on 39 scanned pages: reading plus reading order, against the book's EPUB text.

The new default reader is `v9`, much better than `v8` at small print (12-pixel text: 9.0% error instead of 12.4%);
the scores above are `v9` unless a version is named. EasyOCR and PaddleOCR v5 were
also tested on OpenITI; both are far behind (12–14% against the official labels, see the model page).

## How it works

```
PDF / images ──► page image ──► text lines ──► reader ──► roles + order ──► book rules ──► EPUB / HTML / PDF
                     │               │                          ▲
                     │               └─► English lines ─────────┤
                     └─► layout regions ─────────────────────────┘
```

| step | model | licence |
|---|---|---|
| text lines | PaddleOCR PP-OCRv5 mobile detector (DBNet) | Apache-2.0 |
| layout regions | RT-DETRv2: our fine-tune of Docling's Heron | Apache-2.0 |
| reader | Ketab OCR reader: CNN + transformer, CTC, 5.6 M parameters | Apache-2.0 |
| English lines | PaddleOCR PP-OCRv5 English recognizer (only tiny or blurry Latin text) | Apache-2.0 |
| couplets | small transformer over a page's lines | Apache-2.0 |
| tables | PaddleOCR SLANet+ table structure (ONNX export from RapidAI's rapid-table) | Apache-2.0 |

- **Reader.** It is trained on rendered lines (120 Persian fonts, scan damage) and on real scanned-book lines whose
  text comes from the same book's EPUB. Two readers must agree with the label before a line is kept, and no training
  text overlaps the test sets.
- **Roles and order.** Each line gets a role: body, heading, footnote, poetry, caption, table, code, running header
  or page number. Rules on geometry and text decide the role, with the layout regions as hints. Reading order is
  by column, right to left, with footnotes last and numbered notes in number order. On 120 hand-labelled pages
  (80 held out) the roles are 91.7% right, the reading order 93.1% and the couplet pairs 98.4% (F1).
- **Tables.** The table model reads the grid from the table's image: cells, rows, columns and merged cells. Each line
  our reader read goes into the cell it overlaps most, so the text inside the cells is ours. On 95 test tables it gets
  86% of the structure right, against 30% when rows and columns are guessed from where the text sits. Merged cells
  are kept in EPUB, HTML and Word; Markdown writes a merged cell's text once.
- **Book rules.** These look across the whole book: running headers that repeat with small misreadings, chapter
  numbers, credits and stamps, and a table of contents built from the headings.
- **Outputs.** EPUB 3 with a navigation table of contents. A Word document (.docx) with right-to-left paragraphs and
  tables, headings for Word's navigation pane, couplets side by side and the pictures. Markdown with the pictures in
  `assets/`. One HTML file. A searchable PDF that keeps the original scanned images (colours and resolution as
  scanned) under an invisible text layer; an old text layer on the scan is taken out.

## Why the printed page

The output copies what the book prints. Some test sets use an edited text instead. In a check of 39 random OpenITI
lines, 31 labels differ from the page: dropped vowel marks, and words split that the page prints joined. Scored
against those labels, a model that copies the page loses points for being right, so we also score against the page
itself.

## Limits

- Printed text only: no handwriting.
- Formulas come out as pictures. Tables printed over a photo or a large watermark can still split cells wrongly.
- Text in pictures is not read, except in pictures made mostly of text lines (charts of labelled boxes): their text
  is written after the picture.
- Some fonts print the zero as a ring nearly as big as the other digits; Ketab OCR sometimes reads that ring as ۵
  (`v3` rarely does).

## Train on your own data

```bash
git clone https://github.com/iw4p/ketab-ocr && cd ketab-ocr
pip install -r train/requirements.txt
python train/finetune.py --data my_lines --out my-model.onnx
```

`my_lines/labels.tsv` lists one image per line: `<file name><TAB><text>`. The script starts from `v9`, keeps the
best epoch and writes `my-model.onnx` for the library.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## License

Apache-2.0, code and models.
