# OCR Benchmark Report

Hardware: NVIDIA GeForce RTX 3080 Laptop GPU (8 GB VRAM)

Images: 3 Persian bank receipts in project root.

## Summary

| Engine | Status | Avg sec/img | Peak GPU MiB | Mean hit ratio | Amounts | Names |
|--------|--------|-------------|--------------|----------------|---------|-------|
| `chandra_4bit` | ok | 44.95 | 5425 | 0.865 | 9 | 9 |
| `chandra_bf16` | oom_or_load_error | — | — | — | — | — |
|  | _OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a t_ | | | | | |
| `deepseek_ocr` | ok | 3.57 | 7031 | 0.291 | 9 | 3 |
| `dots_ocr` | ok | 5.42 | 7657 | 0.675 | 6 | 9 |
| `dots_ocr:dots.ocr` | error,ok | 0.36 | 7605 | 0.0 | 0 | 0 |
| `easyocr_fa` | ok | 5.91 | 283 | 0.436 | 3 | 7 |
| `glm-ocr` | ok | — | — | 0.021 | 0 | 0 |
| `ocrspace_e2_auto` | ok | 2.68 | — | 0.125 | 0 | 2 |
| `ocrspace_e3_auto` | ok | 4.28 | — | 0.668 | 15 | 11 |
| `ocrspace_e3_fas` | ok | 4.31 | — | 0.814 | 18 | 12 |
| `paddleocr_arabic` | ok | 1.0 | 155 | 0.271 | 0 | 3 |
| `paddleocr_vl` | error | — | — | — | — | — |
|  | _A dependency error occurred during pipeline creation. Please refer to the instal_ | | | | | |
| `surya` | ok | 0.97 | 3995 | 0.497 | 6 | 0 |
| `tesseract_fas` | ok | 0.52 | 115 | 0.114 | 0 | 10 |

## Ranking by ground-truth hit ratio

1. **chandra_4bit** — hit_ratio=0.865, avg_time=44.95s, peak_vram=5425 MiB
2. **ocrspace_e3_fas** — hit_ratio=0.814, avg_time=4.31s, peak_vram=— MiB
3. **dots_ocr** — hit_ratio=0.675, avg_time=5.42s, peak_vram=7657 MiB
4. **ocrspace_e3_auto** — hit_ratio=0.668, avg_time=4.28s, peak_vram=— MiB
5. **surya** — hit_ratio=0.497, avg_time=0.97s, peak_vram=3995 MiB
6. **easyocr_fa** — hit_ratio=0.436, avg_time=5.91s, peak_vram=283 MiB
7. **deepseek_ocr** — hit_ratio=0.291, avg_time=3.57s, peak_vram=7031 MiB
8. **paddleocr_arabic** — hit_ratio=0.271, avg_time=1.0s, peak_vram=155 MiB
9. **ocrspace_e2_auto** — hit_ratio=0.125, avg_time=2.68s, peak_vram=— MiB
10. **tesseract_fas** — hit_ratio=0.114, avg_time=0.52s, peak_vram=115 MiB
11. **glm-ocr** — hit_ratio=0.021, avg_time=—s, peak_vram=— MiB
12. **dots_ocr:dots.ocr** — hit_ratio=0.0, avg_time=0.36s, peak_vram=7605 MiB

## Per-image detail

### chandra_4bit

- **photo_2026-07-15_15-46-24.jpg**: status=ok time=60.695s hits=15/16 amounts=['1501000', '1,501,000', '۱,۵۰۱,۰۰۰'] names=['محمدعرفان', 'عظیمی'] gpu=5425MiB
  - preview: `15:18 |  | LTE 94 |  | ✓ تراکنش موفق |  | تراکنش با موفقیت انجام شد. |  | < |  | ۱۰ لوتوس |  | تعداد امتیاز دریافتی |  | ۱۴۰۵/۰۴/۲۴ ۱۵:۱۸ |  | زمان |  | ۱۸۰۸۹۰۱۲۳۹۰۹ |  | کد ارجاع |  | ۶۱۰۴۲۳\*\*\*\*\*۴۴۳۵ |  | شماره کارت مبدأ |  | ۱,۵۰۱,۰۰۰ ریال |  | مبلغ |  | محمدعرفان عظیمی |  | نام دارنده کارت مقصد |  | بانک پارسیان |  | بانک مقصد |  | ۶۲۲۱۰۶۱۲۵۴۰۴۴۶۰۷ |  | شماره کارت مقصد |  | ![Illustration of a smartphone displaying a lottery app with green money bills and a large orange a`
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=37.506s hits=13/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=['محمدعرفان', 'عظیمی', 'شیرین', 'رشنو'] gpu=5425MiB
  - preview: `درخواست موفق |  | مبلغ ۱,۶۰۱,۳۹۰ ریال |  | نوع تراکنش انتقال وجه کارت به کارت |  | مبدأ ۵۸۹۴-۶۳\*\*-\*\*\*\*-۱۰۳۷ |  | مقصد ۶۲۲۱-۰۶\*\*-\*\*\*\*-۴۶۰۷ |  | نام دارنده کارت محمدعرفان عظیمی |  | مبلغ ۱,۶۰۱,۳۹۰ ریال |  | نام بانک بانک پارسیان |  | نام واریز کننده شیرین رشنو |  | تاریخ ۱۴۰۵/۰۴/۲۴ |  | ساعت ۱۵:۲۱:۲۹ |  | شماره پیگیری ۱۹۶۶۴۴ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=36.645s hits=11/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=['محمدعرفان', 'عظیمی', 'بادیا'] gpu=5425MiB
  - preview: `![Logo of Bank Parsian (Bank Parsian) featuring a stylized tree and the text 'بنک پارسیان' (Bank Parsian) inside a circle.](52687fc0dcb3dc203742c29b08f4f197_1_img.webp)![Green arrow pointing to the left.](52687fc0dcb3dc203742c29b08f4f197_2_img.webp)![Logo of Bank Parsian (Bank Parsian) featuring a stylized tree and the text 'بنک پارسیان' (Bank Parsian) inside a circle.](52687fc0dcb3dc203742c29b08f`

### chandra_bf16

- status=oom_or_load_error error=OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 7.66 GiB of which 5.75 MiB is free. Including non-PyTorch memory, this process has 7.51 GiB memory in u

### deepseek_ocr

- status=error error=load failed: ImportError: This modeling file requires the following packages that were not found in your environment: matplotlib, requests. Run `pip install matplotlib requests`
- status=error error=load failed: ImportError: cannot import name 'LlamaFlashAttention2' from 'transformers.models.llama.modeling_llama' (/home/sixpath/Codes/OCR/.venvs/chandra/lib/python3.12/site-packages/transformers/mo
- status=error error=load failed: ImportError: cannot import name 'is_torch_fx_available' from 'transformers.utils.import_utils' (/home/sixpath/Codes/OCR/.venvs/chandra/lib/python3.12/site-packages/transformers/utils/impo
- status=error error=load failed: AttributeError: 'DeepseekOCRConfig' object has no attribute 'pad_token_id'
- status=incompatible error=Model code targets transformers~4.46 (LlamaFlashAttention2, pad_token_id, attention_dropout). Fails to construct under transformers 5.13 without dedicated venv
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=4.716s hits=0/16 amounts=[] names=[] gpu=7031MiB
  - preview: `15:18 |  | تراکنش موفق   | تراکنش با موفقیت انجام شد. |  | تعداد امتیاز دریافتی   | م 1 نوروزی   | زمان   | ۱۴۰۵/۰۵/۲۴ ۱۵:۱۸   | کد ارجاع   | ۱۸۰۹۸۰۱۲۹۰۹   | شماره کارت مبدا   | ۶۱۴۳۳******۴۴۳۵   | مبلغ   | ۱,۵۰۱,۰۰۰   | نام دارنده کارت مقصد   | محمد فرغان عظیمی   | بانک مقصد   | بانک پارسیان   | شماره کارت مقصد   | ۶۲۲۱۰۲۱۵۴۰۴۴۶۰۷   |  | سقف کارت به کارت در تای   | ۱۵ میلیون شد   |  | کارت به کارت   | کارت به کارت | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=3.875s hits=0/16 amounts=[] names=[] gpu=7031MiB
  - preview: `# رایگان کارگران   | REFAH KARGARAN BANK   |  | ## درخواست موفق   |  | ### مبلغ ۱,۶۰۱,۳۹۰ ریال   |  | #### نوع تراکنش   | انتقال وجه کارت به کارت   |  | مبدا   | ۵۸۹۶-۶۳***-۱۰۳۷   |  | مقصد   | ۶۲۲۱-۰۶***-۴۶۰۷   |  | نام دارنده کارت   | محمد فران عظیمی   |  | مبلغ   | ۱,۶۰۱,۳۹۰ ریال   |  | نام بانک   | بانک پارسیان   |  | نام واریز کننده   | شیرین رشو   |  | تاریخ   | ۱۴۰۵/۰۴/۲۴   |  | ساعت   | ۱۵:۲۱:۲۹   |  | شماره پیگیری   | ۱۹۶۶۴۴ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=2.185s hits=0/13 amounts=[] names=[] gpu=7025MiB
  - preview: `محمد فرکانس   | میتم بادپا   | ۶۲۷۱ **** **** ۴۶۰۷   | ۶۲۷۱ **** **** ۴۶۴۰   |  | ۵,۶۰۱,۴۷۰   | مبلغ (ریال)   |  | ۰۵/۴/۲۴-۱۵:۳۶:۴۰   | زمان تراکنش   | ۷۸۲۶۷۳۵۳۶۹۸   | شماره بازیابی | `
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=4.586s hits=12/16 amounts=['1501000', '1,501,000', '۱,۵۰۱,۰۰۰'] names=['عظیمی'] gpu=7031MiB
  - preview: `15:18 |  | تراکنش موفق   | تراکنش با موفقیت انجام شد. |  | تعداد امتیاز دریافتی   | م 1 نوروزی   | زمان   | ۱۴۰۵/۰۵/۲۴ ۱۵:۱۸   | کد ارجاع   | ۱۸۰۹۸۰۱۲۹۰۹   | شماره کارت مبدا   | ۶۱۴۳۳******۴۴۳۵   | مبلغ   | ۱,۵۰۱,۰۰۰   | نام دارنده کارت مقصد   | محمد فرغان عظیمی   | بانک مقصد   | بانک پارسیان   | شماره کارت مقصد   | ۶۲۲۱۰۲۱۵۴۰۴۴۶۰۷   |  | سقف کارت به کارت در تای   | ۱۵ میلیون شد   |  | کارت به کارت   | کارت به کارت | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=3.849s hits=11/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=['عظیمی', 'شیرین'] gpu=7031MiB
  - preview: `# رایگان کارگران   | REFAH KARGARAN BANK   |  | ## درخواست موفق   |  | ### مبلغ ۱,۶۰۱,۳۹۰ ریال   |  | #### نوع تراکنش   | انتقال وجه کارت به کارت   |  | مبدا   | ۵۸۹۶-۶۳***-۱۰۳۷   |  | مقصد   | ۶۲۲۱-۰۶***-۴۶۰۷   |  | نام دارنده کارت   | محمد فران عظیمی   |  | مبلغ   | ۱,۶۰۱,۳۹۰ ریال   |  | نام بانک   | بانک پارسیان   |  | نام واریز کننده   | شیرین رشو   |  | تاریخ   | ۱۴۰۵/۰۴/۲۴   |  | ساعت   | ۱۵:۲۱:۲۹   |  | شماره پیگیری   | ۱۹۶۶۴۴ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=2.193s hits=4/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=[] gpu=7025MiB
  - preview: `محمد فرکانس   | میتم بادپا   | ۶۲۷۱ **** **** ۴۶۰۷   | ۶۲۷۱ **** **** ۴۶۴۰   |  | ۵,۶۰۱,۴۷۰   | مبلغ (ریال)   |  | ۰۵/۴/۲۴-۱۵:۳۶:۴۰   | زمان تراکنش   | ۷۸۲۶۷۳۵۳۶۹۸   | شماره بازیابی | `

### dots_ocr

- status=incompatible error=Loads on 8GB (~6.1GiB) under transformers 5.13 but generation returns empty / no-text; official path expects vLLM or older stack
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=7.436s hits=14/16 amounts=['1501000', '1,501,000', '۱,۵۰۱,۰۰۰'] names=['محمدعرفان', 'عظیمی'] gpu=7657MiB
  - preview: `15:18 |  |  LTE 94 |  | ترکانش موفق |  | ترکانش با موفقیت انجام شد. |  | تعداد امتیاز دریافتی |  | ۱۰ لوتوس |  | ۱۴۰۵/۰۴/۲۴ ۱۵:۱۸ |  | زمان |  | ۱۸۰۸۹۰۱۲۳۹۰۹ |  | کد ارجاع |  | ۶۱۰۴۳۳********۴۴۳۵ |  | شماره کارت میدا |  | ۱,۵۰۱,۰۰۰ ریال |  | مبلغ |  | محمدعرفان عظیمی |  | نام دارنده کارت مقصد |  | بانک پارسیان |  | بانک مقصد |  | ۶۲۲۱۰۶۱۲۵۰۴۴۶۰۷ |  | شماره کارت مقصد |  | سقف کارت به کارت در تاپ |  | ۱۵ میلیون شد |  | کارت به کارت < |  | میں اشتراک گذاری |  | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=5.142s hits=11/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=['محمدعرفان', 'عظیمی', 'شیرین', 'رشنو'] gpu=6857MiB
  - preview: `مبلغ ۱,۶۰۱,۳۹۰ ریال |  | نوع تراکنش |  | انتقال وجه کارت به کارت |  | مبلغ ۱,۶۰۱,۳۹۰ ریال |  | میدا |  | ۵۸۹۴-۶۳**-****-۱۰۳۷ |  | مقصد |  | ۶۲۲۱-۰۶**-****-۴۶۰۷ |  | نام دارنده کارت |  | محمدعرفان عظیمی |  | مبلغ |  | نام بانک |  | بانک پارسیان |  | نام واریز کننده |  | شیرین رشنو |  | تاریخ |  | ۱۴۰۵/۰۴/۲۴ |  | ساعت |  | ۱۵:۲۱:۲۹ |  | شماره پیگیری |  | ۱۹۶۶۴۴ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=3.696s hits=6/13 amounts=[] names=['محمدعرفان', 'عظیمی', 'میثم'] gpu=7153MiB
  - preview: `محمدعرفان عظیمی |  | ٦٢٢١ **** ٢٦٠٧ |  | میثم بادپا |  | ٦٢٢١ **** ٦٤٤٠ |  | ٥,٦٠١,٣٧٠ |  | مبلغ (ریال) |  | ٠٥/٤/٢٢-١٥:٣٦:٤٠ |  | ٧٨٢٦٧٣٤٥٣٦٩٨ |  | زمان تراکنش |  | شماره بازیابی | `

### dots_ocr:dots.ocr

- **photo_2026-07-15_15-46-24.jpg**: status=error time=0.071s hits=None/None amounts=None names=None gpu=6135MiB
- **photo_2026-07-15_15-46-34.jpg**: status=error time=0.042s hits=None/None amounts=None names=None gpu=6135MiB
- **photo_2026-07-15_15-46-37.jpg**: status=error time=0.053s hits=None/None amounts=None names=None gpu=6135MiB
- **photo_2026-07-15_15-46-24.jpg**: status=error time=0.155s hits=None/None amounts=None names=None gpu=6161MiB
- **photo_2026-07-15_15-46-34.jpg**: status=error time=0.046s hits=None/None amounts=None names=None gpu=6161MiB
- **photo_2026-07-15_15-46-37.jpg**: status=error time=0.054s hits=None/None amounts=None names=None gpu=6161MiB
- **photo_2026-07-15_15-46-24.jpg**: status=error time=0.508s hits=None/None amounts=None names=None gpu=7289MiB
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=1.088s hits=0/16 amounts=[] names=[] gpu=7605MiB
  - preview: ` | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=0.819s hits=0/16 amounts=[] names=[] gpu=7387MiB
  - preview: ` | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=0.735s hits=0/13 amounts=[] names=[] gpu=7139MiB
  - preview: ` | `

### easyocr_fa

- status=error error=No module named 'easyocr'
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=6.424s hits=6/16 amounts=[] names=['محمدعرفان', 'عظیمی'] gpu=283MiB
  - preview: `15:18 | 94/ LTE | تراكنش موفق تراكنش با موفقيت انجام | تعداد امتیاز دریافتی | ١٨؛١٥ ١٤٥٥/٥٤/٢٤ | زمان | ١٨٥٨٩٥١٢٣٩٥٩ | کد ارجاع | ٤٤٣٥*»****٦١٥٤٣٣ | شماره کارت مبدا | ٥٥١٥٥٥ر١ ريال | د | محمدعرفان عظیمی | نام دارنده کارت مقصد | بانک پارسيان | بانک مقصد | ٦٢٢١٥٦١٢٥٤٠٤٤٦٥٧ | شماره کارت مفمط | سقف کارت به کارت در ٥ا میلیون شد کارت به کارت | اشتراک گذاری | لوتوس | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=6.383s hits=10/16 amounts=[] names=['محمدعرفان', 'عظیمی', 'رشنو'] gpu=283MiB
  - preview: `بانک رفاه کارگران REFAH KARGARAN BANK | درخواست موفق | مبلغ ٣٩٠ر٦٥١ر١ ريال | انتقال وجه کارت به کارت | نوع تراکنش | ١٥٣٧-**** **٦٣-٥٨٩٤ | ٤٦٥٧-****_**٥-٦٢٢١ | مقصد | نام دارنده کارت محمدعرفان عظیمی مبلغ »٦٥١٣٩٠ ریال نام بانک بانک پارسیان | شیر! رین رشنو | نام واريز کننده | ١٤٥٥/٥٤/٢٤ | ١٥:٢١:٢٩ | ساعت | ١٩٦٦٤٤ | شماره پیگیری | مبدا | تاریخ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=4.933s hits=4/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=['محمدعرفان', 'میثم'] gpu=283MiB
  - preview: `محمدعرفان عظ یمی ٦٢٢I **** **** ٤٦٥٧ | میثم بادپا | ٦٢٢I *xx* **** ٦٤F٥ | ٥،٦٠١،٤٧٠ | مبلغ ) ریال ( | ١٥:٣٦:٤٠-٥٥/٤/٢٤ ٧٨٢٦٧٣٤٥٣٦٩٨ | زمان تراکنش | شماره بازیابی | `

### glm-ocr

- **photo_2026-07-15_15-46-24.jpg**: status=ok time=Nones hits=0/16 amounts=[] names=[] gpu=NoneMiB
  - preview: `15:18 LTE 94 | تورکشن موقعی | تورکشن با موقعیت اضافه شده. | نمایش اعضای درامپیست | 1 آرگومان | 1F0Ω/0F/7F 10:1A | 1A0190144909 | كد ارجاع | شاهام کارون مدل | 910FFFFFFFFFFFF | مبلغ | 000,10,10,000 | تام دارنته کارون مدل | محصول ریال تخصص | بانک ماده | بانک بورسین | شاهام کارون مدل | 947109140F0FFF9V | سهم کارون به کاررون در جریان | 15 | حفظ اعضای درامپیست | < کد ارجاع کنترل | تورکشن کنترل`
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=Nones hits=1/16 amounts=[] names=[] gpu=NoneMiB
  - preview: `بندرورسنت کاریaran | REFAH KARGARAN BANK | در روش صرفی | مبلغ ۱,۹۵۱,۳۴۹۰ | توکن تربیت | استثناء وجه کار رست به کار رست | ۸۱9F-۹4***-****-۱0۲۷ | مقدار | ۹4۲1-۰۹***-****-۱0۲۷ | تام داریدا کار رست | محاسبه رفتار چشمی | راست ۱,۹۵۱,۳۴۹۰ | مبلغ | تام بانک | باکت پروسنتی | تام وار逊 کیندوس | شبیربند روشی | ۱۳۵/۰۴/۲۴ | ساکن | ۱۵:41:49 | شبارو برگری | ۱۹۶۷۴۴`
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=Nones hits=0/13 amounts=[] names=[] gpu=NoneMiB
  - preview: `محمد رسیدن عباسس | 9471 **** **** F90V | مشیم بادان | 9471 **** **** 9FF0 | مبلغ (رالب) | ۵,۴۰۱,FV | ○Ω/F/YF-1Ω:۳۶:F0 | زمان تراکمین | ۷ЛРУVМФΩ۳۶۹۸ | شمار بادان`

### ocrspace_e2_auto

- **photo_2026-07-15_15-46-24.jpg**: status=ok time=2.488s hits=1/16 amounts=[] names=[] gpu=NoneMiB
  - preview: `94 | :!. LTE | 15:18 | • تراكنش موفق | تراكنش با موفقيت انجام شد. | ١٥ لوتوس | < | تعداد امتياز دريافتى | ١٢٠٥/٠٢/٢٢ ١٥:١٨ | زمان | ١٨٥٨٩٠١٢٣٩٠٩ | كد ارجاع | ١٠F٣٣******FF٣٥ | شماره كارت مبدا | ١,٥٠١,٠٠٥ ريال | مبلغ | محمد عرفان عظيمى | نام دارنده كارت مقصد | بانك پارسيان | بانك مقصد | ٢٢٢١٠٢١٢٥٢٠٢٢٢٠٧ | شماره كارت مقصد | سقف كارت به كارت در تاب | ١٥ ميليون شد | ‹ كارت به كارت | 5. | م اشتراك كذارى | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=2.775s hits=5/16 amounts=[] names=['رشنو'] gpu=NoneMiB
  - preview: `بانك رفاه كاركران | REFAH KARGARAN BANK | انتقال وجه كارت به كارت | نوع تراكنش | ******٠ ٢٣-٨٩٣ | مبدا | ****_***٣٢١-٥ | مقصد | نام دارنده كارت | مبلغ | نام بانك | نام واريز كننده | تاريخ | ساعت | شماره پيكَيرى | درخواست موفق | مبلغ ١,٢٠١,٣٩٠ ريال | محمد عرفان عظيمى | ١,٢٠١,٣٩٥ | ريال | بانك پارسيان | شيرين رشنو | ١٢٠٥/٠٢/٢F | ١٥:٢١:٢٩ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=2.72s hits=0/13 amounts=[] names=[] gpu=NoneMiB
  - preview: `إنك بإرسيان | ميثم باديا | ٢٢٢ ********$FFO | مبلغ (ريال) | زمان تراكنش | شماره بازيابى | محمد عرفان عظ يمى | ٢٢٢)********FSoV | ٢٠١,F٧٥,ه | ٢/٢٢-١٥:٣٢:٢٥/ه٠ | ٧٨٢٢٧٣٢٥٣٢٩٨ | `
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=3.351s hits=1/16 amounts=[] names=[] gpu=NoneMiB
  - preview: `94 | :!. LTE | 15:18 | • تراكنش موفق | تراكنش با موفقيت انجام شد. | ١٥ لوتوس | < | تعداد امتياز دريافتى | ١٢٠٥/٠٢/٢٢ ١٥:١٨ | زمان | ١٨٥٨٩٠١٢٣٩٠٩ | كد ارجاع | ١٠F٣٣******FF٣٥ | شماره كارت مبدا | ١,٥٠١,٠٠٥ ريال | مبلغ | محمد عرفان عظيمى | نام دارنده كارت مقصد | بانك پارسيان | بانك مقصد | ٢٢٢١٠٢١٢٥٢٠٢٢٢٠٧ | شماره كارت مقصد | سقف كارت به كارت در تاب | ١٥ ميليون شد | ‹ كارت به كارت | 5. | م اشتراك كذارى | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=2.26s hits=5/16 amounts=[] names=['رشنو'] gpu=NoneMiB
  - preview: `بانك رفاه كاركران | REFAH KARGARAN BANK | انتقال وجه كارت به كارت | نوع تراكنش | ******٠ ٢٣-٨٩٣ | مبدا | ****_***٣٢١-٥ | مقصد | نام دارنده كارت | مبلغ | نام بانك | نام واريز كننده | تاريخ | ساعت | شماره پيكَيرى | درخواست موفق | مبلغ ١,٢٠١,٣٩٠ ريال | محمد عرفان عظيمى | ١,٢٠١,٣٩٥ | ريال | بانك پارسيان | شيرين رشنو | ١٢٠٥/٠٢/٢F | ١٥:٢١:٢٩ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=2.48s hits=0/13 amounts=[] names=[] gpu=NoneMiB
  - preview: `إنك بإرسيان | ميثم باديا | ٢٢٢ ********$FFO | مبلغ (ريال) | زمان تراكنش | شماره بازيابى | محمد عرفان عظ يمى | ٢٢٢)********FSoV | ٢٠١,F٧٥,ه | ٢/٢٢-١٥:٣٢:٢٥/ه٠ | ٧٨٢٢٧٣٢٥٣٢٩٨ | `

### ocrspace_e3_auto

- **photo_2026-07-15_15-46-24.jpg**: status=ok time=1.988s hits=0/16 amounts=[] names=[] gpu=NoneMiB
  - preview: `. LTE 94 | # تراکنش موفق | تراکنش با موفقیت انجام شد. |  | تعداد امتیاز دریافتی | < ۱۰ لوتوس |  | زمان | ۱۴۰۵/۰۴/۲۴ ۱۵:۱۸ |  | کد ارجاع | ۱۸۰۸۹۰۱۲۳۹۰۹ |  | شماره کارت مبدا | ۶۱۰۴۳۳******۴۴۳۵ |  | مبلغ | ۱,۵۰۱,۰۰۰ ریال |  | نام دارنده کارت مقصد | محمد عرفان عظیمی |  | بانک مقصد | بانک پارسیان |  | شماره کارت مقصد | ۶۲۲۱۰۶۱۲۵۴۰۴۴۶۰۷ |  | سقف کارت به کارت در تاپ | **۱۵ میلیون شد** | کارت به کارت |  | مه اشتراک گذاری | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=4.581s hits=14/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=['عظیمی', 'شیرین', 'رشنو'] gpu=NoneMiB
  - preview: `--- OCR Start --- | بانک رفاه کارگران | REFAH KARGARAN BANK | نوع تراکنش | درخواست موفق | مبلغ ۱,۶۰۱,۳۹۰ ریال | انتقال وجه کارت به کارت | مبدا | مقصد | ۵۸۹۴-۶۳******-۱۰۳۷ | ۶۲۲۱-۰۶**-****-۴۶۰۷ | مبلغ | نام دارنده کارت | موفق | محمد عرفان عظیمی | ۱,۶۰۱,۳۹۰ ریال | نام بانک | بانک پارسیان | نام واریز کننده | شیرین رشنو | تاریخ | ۱۴۰۵/۰۴/۲۴ | ۱۵:۲۱:۲۹ | ساعت | شماره پیگیری | ۱۹۶۶۴۴ | --- OCR End --- | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=3.815s hits=9/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=['عظیمی', 'میثم'] gpu=NoneMiB
  - preview: `بانک پارسیان | میثم بادپا | بانک پارسیان | محمد عرفان عظیمی | ۶۲۲۱ **** **** ۴۶۰۷ | ۶۲۲۱ **** **** ۶۴۴۰ | ۵,۶۰۱,۴۷۰ | مبلغ (ریال) | زمان تراکنش | شماره بازیابی | ۰۵/۴/۲۴-۱۵:۳۶:۴۰ | ۷۸۲۶۷۳۴۵۳۶۹۸ | `
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=5.812s hits=14/16 amounts=['1501000', '1,501,000', '۱,۵۰۱,۰۰۰'] names=['عظیمی'] gpu=NoneMiB
  - preview: `. LTE 94 | # تراکنش موفق | تراکنش با موفقیت انجام شد. |  | تعداد امتیاز دریافتی | < ۱۰ لوتوس |  | زمان | ۱۴۰۵/۰۴/۲۴ ۱۵:۱۸ |  | کد ارجاع | ۱۸۰۸۹۰۱۲۳۹۰۹ |  | شماره کارت مبدا | ۶۱۰۴۳۳******۴۴۳۵ |  | مبلغ | ۱,۵۰۱,۰۰۰ ریال |  | نام دارنده کارت مقصد | محمد عرفان عظیمی |  | بانک مقصد | بانک پارسیان |  | شماره کارت مقصد | ۶۲۲۱۰۶۱۲۵۴۰۴۴۶۰۷ |  | سقف کارت به کارت در تاپ | **۱۵ میلیون شد** | کارت به کارت |  | مه اشتراک گذاری | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=5.027s hits=14/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=['عظیمی', 'شیرین', 'رشنو'] gpu=NoneMiB
  - preview: `--- OCR Start --- | بانک رفاه کارگران | REFAH KARGARAN BANK | نوع تراکنش | درخواست موفق | مبلغ ۱,۶۰۱,۳۹۰ ریال | انتقال وجه کارت به کارت | مبدا | مقصد | ۵۸۹۴-۶۳******-۱۰۳۷ | ۶۲۲۱-۰۶**-****-۴۶۰۷ | مبلغ | نام دارنده کارت | موفق | محمد عرفان عظیمی | ۱,۶۰۱,۳۹۰ ریال | نام بانک | بانک پارسیان | نام واریز کننده | شیرین رشنو | تاریخ | ۱۴۰۵/۰۴/۲۴ | ۱۵:۲۱:۲۹ | ساعت | شماره پیگیری | ۱۹۶۶۴۴ | --- OCR End --- | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=4.484s hits=9/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=['عظیمی', 'میثم'] gpu=NoneMiB
  - preview: `بانک پارسیان | میثم بادپا | بانک پارسیان | محمد عرفان عظیمی | ۶۲۲۱ **** **** ۴۶۰۷ | ۶۲۲۱ **** **** ۶۴۴۰ | ۵,۶۰۱,۴۷۰ | مبلغ (ریال) | زمان تراکنش | شماره بازیابی | ۰۵/۴/۲۴-۱۵:۳۶:۴۰ | ۷۸۲۶۷۳۴۵۳۶۹۸ | `

### ocrspace_e3_fas

- **photo_2026-07-15_15-46-24.jpg**: status=ok time=4.354s hits=14/16 amounts=['1501000', '1,501,000', '۱,۵۰۱,۰۰۰'] names=['عظیمی'] gpu=NoneMiB
  - preview: `. LTE 94 | # تراکنش موفق | تراکنش با موفقیت انجام شد. |  | تعداد امتیاز دریافتی | < ۱۰ لوتوس |  | زمان | ۱۴۰۵/۰۴/۲۴ ۱۵:۱۸ |  | کد ارجاع | ۱۸۰۸۹۰۱۲۳۹۰۹ |  | شماره کارت مبدا | ۶۱۰۴۳۳******۴۴۳۵ |  | مبلغ | ۱,۵۰۱,۰۰۰ ریال |  | نام دارنده کارت مقصد | محمد عرفان عظیمی |  | بانک مقصد | بانک پارسیان |  | شماره کارت مقصد | ۶۲۲۱۰۶۱۲۵۴۰۴۴۶۰۷ |  | سقف کارت به کارت در تاپ | **۱۵ میلیون شد** | کارت به کارت |  | مه اشتراک گذاری | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=4.341s hits=14/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=['عظیمی', 'شیرین', 'رشنو'] gpu=NoneMiB
  - preview: `بانک رفاه کارگران | REFAH KARGARAN BANK | نوع تراکنش | درخواست موفق | مبلغ ۱,۶۰۱,۳۹۰ ریال | انتقال وجه کارت به کارت | مبدا | مقصد | ۵۸۹۴-۶۳******-۱۰۳۷ | ۶۲۲۱-۰۶**-****-۴۶۰۷ | مبلغ | نام دارنده کارت | محمد عرفان عظیمی | ۱,۶۰۱,۳۹۰ ریال | نام بانک | بانک پارسیان | نام واریز کننده | شیرین رشنو | تاریخ | ۱۴۰۵/۰۴/۲۴ | ۱۵:۲۱:۲۹ | ساعت | شماره پیگیری | ۱۹۶۶۴۴ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=3.71s hits=9/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=['عظیمی', 'میثم'] gpu=NoneMiB
  - preview: `بانک پارسیان | میثم بادپا | بانک پارسیان | محمد عرفان عظیمی | ۶۲۲۱ **** **** ۴۶۰۷ | ۶۲۲۱ **** **** ۶۴۴۰ | ۵,۶۰۱,۴۷۰ | مبلغ (ریال) | زمان تراکنش | شماره بازیابی | ۰۵/۴/۲۴-۱۵:۳۶:۴۰ | ۷۸۲۶۷۳۴۵۳۶۹۸ | `
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=4.92s hits=14/16 amounts=['1501000', '1,501,000', '۱,۵۰۱,۰۰۰'] names=['عظیمی'] gpu=NoneMiB
  - preview: `. LTE 94 | # تراکنش موفق | تراکنش با موفقیت انجام شد. |  | تعداد امتیاز دریافتی | < ۱۰ لوتوس |  | زمان | ۱۴۰۵/۰۴/۲۴ ۱۵:۱۸ |  | کد ارجاع | ۱۸۰۸۹۰۱۲۳۹۰۹ |  | شماره کارت مبدا | ۶۱۰۴۳۳******۴۴۳۵ |  | مبلغ | ۱,۵۰۱,۰۰۰ ریال |  | نام دارنده کارت مقصد | محمد عرفان عظیمی |  | بانک مقصد | بانک پارسیان |  | شماره کارت مقصد | ۶۲۲۱۰۶۱۲۵۴۰۴۴۶۰۷ |  | سقف کارت به کارت در تاپ | **۱۵ میلیون شد** | کارت به کارت |  | مه اشتراک گذاری | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=3.983s hits=14/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=['عظیمی', 'شیرین', 'رشنو'] gpu=NoneMiB
  - preview: `بانک رفاه کارگران | REFAH KARGARAN BANK | نوع تراکنش | درخواست موفق | مبلغ ۱,۶۰۱,۳۹۰ ریال | انتقال وجه کارت به کارت | مبدا | مقصد | ۵۸۹۴-۶۳******-۱۰۳۷ | ۶۲۲۱-۰۶**-****-۴۶۰۷ | مبلغ | نام دارنده کارت | محمد عرفان عظیمی | ۱,۶۰۱,۳۹۰ ریال | نام بانک | بانک پارسیان | نام واریز کننده | شیرین رشنو | تاریخ | ۱۴۰۵/۰۴/۲۴ | ۱۵:۲۱:۲۹ | ساعت | شماره پیگیری | ۱۹۶۶۴۴ | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=4.557s hits=9/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=['عظیمی', 'میثم'] gpu=NoneMiB
  - preview: `بانک پارسیان | میثم بادپا | بانک پارسیان | محمد عرفان عظیمی | ۶۲۲۱ **** **** ۴۶۰۷ | ۶۲۲۱ **** **** ۶۴۴۰ | ۵,۶۰۱,۴۷۰ | مبلغ (ریال) | زمان تراکنش | شماره بازیابی | ۰۵/۴/۲۴-۱۵:۳۶:۴۰ | ۷۸۲۶۷۳۴۵۳۶۹۸ | `

### paddleocr_arabic

- **photo_2026-07-15_15-46-24.jpg**: status=ok time=1.012s hits=5/16 amounts=[] names=['محمدعرفان'] gpu=155MiB
  - preview: `15:18 |  LTE 94 | تراكنش موفق | تراكنش با موفقیت انجام شد | < | ١٥ لوتوس | تعداد امتياز دريافتى | ١٣٥٥/٥۴/١٥:١٨ ٢٤ | زمان | ١٨٠٨٩٠١٢٣٩٠٩ | كد ارجاع | ۶١٠۴۳٣*******F٣٥ | شماره كارت مبدا | ،،١ر | مبلغ | محمدعرفان عظيمي | نام دارنده كارت مقصد | بانك پارسیان | بانك مقصد | ۶٢٢١٠٤١٢٥٤٠٤٤٤٠٧ | شماره كارت مقصد | سقف كارت به كارت در تاپ | ١ ميليون شد | كارت به كارت |    ي ي | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=0.841s hits=8/16 amounts=[] names=['محمدعرفان', 'رشنو'] gpu=155MiB
  - preview: `بانك رفاه كارگران | REFAH KARGARAN BANK | درخواست موفق | مبل٠١،٣٩٠،ريال | انتقال وجه كارت به كارت | نوع تراكنش | ۵۸۹۴-۶۳**_****-١٥۳٧ | مبدا | ۶٥-٢٢١۶**_****-۴۶٠٧ | مقصد | محمدعرفانعظيمى | نام دارنده كارت | ١،١،٣٩ريا | مبلغ | بانك پارسیان | نام بانك | شيرين رشنو | نام واريز كننده | ١٣٠٥/٠۴/٢۴ | تاريخ | ١٥٢١٠٢٩ | ساعت | ۱۹۶۶۴۴ | شماره پیگیری | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=1.151s hits=0/13 amounts=[] names=[] gpu=155MiB
  - preview: `متسأميز | متسأن | موةو يوة |  لعيي | Idd3 | ******** | ۶٢٢١ | **** **** | ۶۴F٥ | ٥،۶٥١،۴٧٥ | مبلغ (ريال | ٠٥/۴١٥٣-٢٢۶٠ |  ي يي | ٨M٨ | ييو ييلي  | `

### paddleocr_vl

- status=error error=A dependency error occurred during pipeline creation. Please refer to the installation documentation to ensure all required dependencies are installed.

### surya

- status=error error=Surya API import failed: mid=No module named 'surya.foundation' | legacy=No module named 'surya.ocr' | vlm=?
- status=error error=Surya API import failed: vlm=ModuleNotFoundError: No module named 'openai' | mid=ModuleNotFoundError: No module named 'surya.foundation' | legacy=ModuleNotFoundError: No module named 'surya.ocr'
- status=error error=Surya API import failed: vlm=ModuleNotFoundError: No module named 'surya.inference' | mid=ModuleNotFoundError: No module named 'surya.foundation' | classic=KeyError: 'encoder'
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=0.978s hits=7/16 amounts=[] names=[] gpu=3175MiB
  - preview: `::! LTE 94 | 15:18 | 7) ﺗﺮﺍﻛﻨﺶ ﻣﻮﻓﻖ | ﺗﺮﺍﻛﻨﺶ ﺑﺎ ﻣﻮﻓﻘﻴﺖ ﺍﻧﺠﺎﻡ ﺷﺪ. | © ١٠ ﻟﻮﺗﻮﺱ | ﺗﻌﺪﺍﺩ ﺍﻣﺘﻴﺎﺯ ﺩﺭﻳﺎﻓﺘﻰ | ( | ﺯﻣﺎﻥ | IFod/oF/YF 10:1A | ﻛﺪ ﺍﺭﺟﺎﻉ | ١٨٠٨٩٠١٢٣٩٠٩ | ۶۱۰۴۳۳*********۴۴۳۵ | ﺷﻤﺎﺭﻩ ﻛﺎﺭﺕ ﻣﺒﺪﺃ | ﻣﺒﻠﻎ | ١,۵۰۱,۵۰۱ ﺭﻳﺎﻝ | ﻧﺎﻡ ﺩﺍﺭﻧﺪﻩ ﻛﺎﺭﺕ ﻣﻘﺼﺪ | ﻣﺤﻤﺪﻋﺮﻓﺎﻥ ﻋﻈﻴﻤﻰ | ﺑﺎﻧﮏ ﭘﺎﺭﺳﻴﺎﻥ | ﺑﺎﻧﮏ ﻣﻘﺼﺪ | ۶۲۲۱۰۶۱۲۵۴۰۴۴۶۰۷ | ﺷﻤﺎﺭﻩ ﻛﺎﺭﺕ ﻣﻘﺼﺪ | ﺳﻮﻣﺎ | } ﻛﺎﺭﺕ ﺑﻪ ﻛﺎﺭﺕ | ﺗﻪ ﺍﺷﺘﺮﺍﮎ ﮔﺬﺍﺭﯼ | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=1.11s hits=7/16 amounts=['1601390', '1,601,390', '۱,۶۰۱,۳۹۰'] names=[] gpu=3995MiB
  - preview: `ﺭﻗﺎﻁ ﻛﺎﺭﮔﺮﺍﻧ | ﺎ ﺗﺎ ﺗ | REFAH KARGARAN BANK | ♡ ﺩﺭﺧﻮﺍﺳﺖ ﻣﻮﻓﻖ | ﻣﺒﻠﻎ  ١,۶۰۱,۳۹۰ ﺭﻳﺎﻝ | ﺍﻧﺘﻘﺎﻝ ﻭﺟﻪ ﻛﺎﺭﺕ ﺑﻪ ﻛﺎﺭﺕ | ﻧﻮﻉ ﺗﺮﺍﻛﻨﺶ | ۵۸۹۴-۶۳**-****-10۳۷ | ﻣﺒﺪﺍ |   | ۶۲۲۱-০۶**_****-۴۶۰۷ | ﻣﻘﺼﺪ | ﻧﺎﻡ ﺩﺍﺭﻧﺪﻩ ﻛﺎﺭﺕ | ﻣﺤﻤﺪﻋﺮﻓﺎﻥ  ﻋﻈﻴﻤﻰ | ۰ ١,۶۰۱,۳۰۱,۶۰۱ ﺭﻳﺎﻝ | ﻣﺒﻠﻎ  | ﺑﺎﻧﮏ ﭘﺎﺭﺳﻴﺎﻥ   ( ﺗ | ﻧﺎﻡ ﺑﺎﻧﮏ | ﻧﺎﻡ ﻭﺍﺭﯾﺰ ﮐﻨﻨﺪﻩ | ﺷﻴﺮﻳﻦ ﺭﺷﻨﻮ |  | ﺍﻟﻤﺴﺎﻋﺪ ﺍﻟﻤﺴﺎﻋﺪ ﺍﻟﻤﺴﺎﺣﺔ ﺍﻟﻤﺴﺎﻋﺪ ﺍﻟﻤﺴﺘﻘﻠﺔ ﺍﻟﻤﺴﺘﻘﻠﺔ ﺍﻟﻤﺴﺘﻘﻠﺔ ﺍﻟﻤﺴﺘﻘﺒﺔ ﺍﻟﻤﺴﺘﻮ | ۱۴۰۵/۰۴/۲۴ | ﺗﺎﺭﻳﺦ | ... | ١۵:٢١:٢٩ | ﺳﺎﻋﺖ | 19۶۶۴۴ | ﺷﻤﺎﺭ`
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=0.828s hits=8/13 amounts=['5601470', '5,601,470', '۵,۶۰۱,۴۷۰'] names=[] gpu=3995MiB
  - preview: `\ A | ﻣﺤﻤﺪﻋﺮﻓﺎﻥ ﻋﻈﻳﻤﻰ | ﻣﻴﺜﻢ ﺑﺎﺩﻳﺎ | ۶۲۲۱ **** **** ۶۴۴۰ | ۶۲۲۱ **** **** ۴۶۰۷ | ۵,۶۰۱,۴۷۰ | ﻣﺒﻠﻎ (ﺭﻳﺎﻝ) | ۰۵/۴/۲۴-۱۵:۳۶:۴۰ | ﺯﻣﺎﻥ ﺗﺮﺍﻛﻨﺶ | ۷۸۲۶۷۳۴۵۳۶۹۸ | ﺷﻤﺎﺭﻩ ﺑﺎﺯﻳﺎﺑﻰ |  � | `

### tesseract_fas

- **photo_2026-07-15_15-46-24.jpg**: status=ok time=0.588s hits=2/16 amounts=[] names=['محمدعرفان'] gpu=115MiB
  - preview: `‎j 15:18 i sh Le 3‏ | تراكنش با موفقيت انجام شد. | اف © لوتوس .> | ۱ ۸ ۱۴۹۵/۰۴/۲۴ | > ۱۵۹ | راع ع4 ‎VARS ang‏ | ۹ ریال | محمدعرفان عظيمى | بانک پارسیان | ‎OFF FOV‏ ۳ | سقف كارت به كارت در كاب 2 7 | ‎é ۱ ٠“ > 1 ;‏ | ۸ | ن شد | ۵ ميليون ااا | ‎eon‏ | ‎boas‏ | ‏يج اشتراک گذاری | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=0.48s hits=1/16 amounts=[] names=['محمدعرفان', 'رشنو'] gpu=115MiB
  - preview: `مبلغ ۱۷,۶۰۱,۳۹۰ ريال |  | نوع تراکنش استقال وه ها رکه کارت | ‎Lae‏ سيسمسوعيين | ‎an‏ سيوم | نام دارنده کارت محمدعرفان عظيمى | مبلغ ۵ ريال |  | ينف | له ات پاسیان © | نام واريز كننده شيرين رشنو | تاريخ ۳/۴( | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=0.482s hits=2/13 amounts=[] names=['محمدعرفان', 'عظیمی'] gpu=115MiB
  - preview: `ميثم بادپا محمدعرفان عظیمی | ‎rrr KkKK kK ۳۴۳۰۱۷ rrr) KKK KKK ۶۳۴۰‏ | مبلغ ‎0,701,FVo (Jb)‏ | زهان تراكتش ۵/۴۳/۳۲ | سای ‎VAYFVPFOMFS9A‏ | `
- **photo_2026-07-15_15-46-24.jpg**: status=ok time=0.58s hits=2/16 amounts=[] names=['محمدعرفان'] gpu=115MiB
  - preview: `‎j 15:18 i sh Le 3‏ | تراكنش با موفقيت انجام شد. | اف © لوتوس .> | ۱ ۸ ۱۴۹۵/۰۴/۲۴ | > ۱۵۹ | راع ع4 ‎VARS ang‏ | ۹ ریال | محمدعرفان عظيمى | بانک پارسیان | ‎OFF FOV‏ ۳ | سقف كارت به كارت در كاب 2 7 | ‎é ۱ ٠“ > 1 ;‏ | ۸ | ن شد | ۵ ميليون ااا | ‎eon‏ | ‎boas‏ | ‏يج اشتراک گذاری | `
- **photo_2026-07-15_15-46-34.jpg**: status=ok time=0.444s hits=1/16 amounts=[] names=['محمدعرفان', 'رشنو'] gpu=115MiB
  - preview: `مبلغ ۱۷,۶۰۱,۳۹۰ ريال |  | نوع تراکنش استقال وه ها رکه کارت | ‎Lae‏ سيسمسوعيين | ‎an‏ سيوم | نام دارنده کارت محمدعرفان عظيمى | مبلغ ۵ ريال |  | ينف | له ات پاسیان © | نام واريز كننده شيرين رشنو | تاريخ ۳/۴( | `
- **photo_2026-07-15_15-46-37.jpg**: status=ok time=0.518s hits=2/13 amounts=[] names=['محمدعرفان', 'عظیمی'] gpu=115MiB
  - preview: `ميثم بادپا محمدعرفان عظیمی | ‎rrr KkKK kK ۳۴۳۰۱۷ rrr) KKK KKK ۶۳۴۰‏ | مبلغ ‎0,701,FVo (Jb)‏ | زهان تراكتش ۵/۴۳/۳۲ | سای ‎VAYFVPFOMFS9A‏ | `

## Recommendation (this machine + these images)

- **Best local quality:** `chandra_4bit` (~5.4 GB VRAM, ~45s/image). Correct amounts, names, and tracking codes.
- **Best free cloud API:** `ocrspace_e3_fas` / `ocrspace_e3_auto` (~4–5s/image, no GPU). Near-Chandra quality on these receipts; use a free API key for real use (demo key is rate-limited). Privacy: bank receipts go off-machine.
- **Best local speed/fit:** `surya` classic 0.8.x on CUDA (~4 GB, ~1s/image). Good amounts; Farsi names often Arabic presentation forms.
- **OK CPU baseline:** `easyocr_fa` (~6s/image). Better names than Paddle; amounts often wrong.
- **Weak CPU:** `paddleocr_arabic`, `tesseract_fas` — readable labels only on clean UI.
- **Does not fit / incompatible here:** `chandra_bf16` OOM; `dots.ocr` loads (~6.1 GB) but broken gen on transformers 5.x (needs vLLM); `deepseek_ocr` needs transformers~4.46 venv; Surya 2/vLLM too heavy; `paddleocr_vl` missing deps; `glm-ocr` unusable Farsi.

## Notes

- Hit ratio counts substring matches against a small ground-truth needle list (names, amounts, codes).
- Persian/Western digit variants are normalized for amount checks.
- Round 2: CPU + cloud APIs ran in parallel; GPU models ran sequentially.
- Paddle stack: `paddlepaddle` 3.2.0 CPU + `paddleocr` 3.7.
- Surya stack: `surya-ocr==0.8.3` + torch 2.6 cu124.
- Chandra: `datalab-to/chandra-ocr-2` via transformers + bitsandbytes 4-bit NF4.
- OCR.space: free demo key `helloworld` or env `OCR_SPACE_API_KEY`; Engine 3 + language=fas or auto.
- dots.ocr / DeepSeek-OCR weights are cached under `.cache/hf` for a future pinned-transformers/vLLM retry.

