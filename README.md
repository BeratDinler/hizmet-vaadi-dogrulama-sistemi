# Hizmet Vaadi Doğrulama Sistemi

[![Testler](https://github.com/BeratDinler/hizmet-vaadi-dogrulama-sistemi/actions/workflows/tests.yml/badge.svg)](https://github.com/BeratDinler/hizmet-vaadi-dogrulama-sistemi/actions/workflows/tests.yml)

Otellerin resmi web sitelerinde verdiği hizmet vaatlerini, Türkçe misafir yorumlarıyla vaat düzeyinde karşılaştırarak doğrulayan bir NLP sistemi. Yorumlar parçalara ayrılır, her parça yerel çalışan bir büyük dil modeliyle (Qwen2.5-7B, Ollama) otelin vaat kataloğuna eşlenir ve eşleşen parçaların duygusu fine-tune edilmiş bir BERTurk modeliyle sınıflandırılarak her vaat için **UYUMLU / UYUMSUZ / BELİRSİZ** kararı üretilir. Otel yöneticileri ve turizm acenteleri için bir karar destek prototipidir.

Proje iki şekilde çalışır: binlerce yorumu işleyen **toplu analiz hattı** (`scripts/`) ve tek bir yorumu anında analiz eden **FastAPI canlı servis + web arayüzü** (`app/`).

## Ekran görüntüleri

| Analiz formu | Sonuç kartları | Mobil görünüm |
|---|---|---|
| ![Analiz formu](docs/screenshots/analiz-formu.jpg) | ![Analiz sonucu](docs/screenshots/analiz-sonucu.jpg) | ![Mobil görünüm](docs/screenshots/mobil-gorunum.jpg) |

Demo modu (Ollama ve model kurulumu olmadan):

![Demo modu](docs/screenshots/demo-modu.jpg)

## Özellikler

- **Türkçe'ye duyarlı yorum parçalama:** Cümle sonlarından ve zıtlık bağlaçlarından (*ama, fakat, ancak, lakin, yalnız*) bölerek aynı yorumdaki farklı hizmetlere ait görüşleri ayırır.
- **Yerel LLM ile vaat eşleştirme:** Her parça, yalnızca ait olduğu otelin kataloğuyla birlikte Qwen2.5-7B-Instruct'a gönderilir; model JSON formatında vaat kodları döndürür. Dış API kullanılmaz, veri makineden çıkmaz.
- **Halüsinasyon filtresi:** Katalogda olmayan kodlar otel bazlı bir whitelist ile ayıklanır ve ayrıca raporlanır.
- **Hiyerarşik vaat kataloğu:** 5 otel için 121 vaat; resmi sitelerden alınan 79 DETAY vaat ve genel ifadeleri doğru kategoride tutan 42 GEN satırı. DETAY seçildiğinde aynı ailedeki GEN kodu otomatik düşer.
- **BERTurk duygu sınıflandırma:** `dbmdz/bert-base-turkish-cased` üzerine 3 sınıflı (Negatif / Nötr / Pozitif) fine-tuning.
- **8 GB VRAM'e uygun çalışma:** BERTurk açılışta bir kez yüklenir; boş VRAM eşiğin altına düşerse ya da CUDA bellek hatası alınırsa istek yarıda kalmadan CPU'ya geçer.
- **Canlı web arayüzü:** Otel seçimi, örnek yorumlar, parça bazında renkli karar kartları, güven skoru ve işlem süreleri. Açık/koyu tema ve mobil uyumlu.
- **Demo modu:** `OTEL_DEMO=1` ile Ollama ve BERTurk modeli kurmadan, örnek yorumlar için gerçek sistemden kaydedilmiş cevaplarla çalışır.
- **Raporlama:** Toplu hat otel, vaat ve kategori bazında Excel özetleri ile yerel bir sunum panosu (`web_sunum/`) üretir.

## Kullanılan teknolojiler

| Alan | Teknoloji |
|---|---|
| Dil | Python 3.10+, JavaScript |
| Büyük dil modeli | Qwen2.5-7B-Instruct (Ollama, Q4_K_M, yerel) |
| Duygu modeli | BERTurk (`dbmdz/bert-base-turkish-cased`), Hugging Face Transformers, PyTorch |
| API | FastAPI, Uvicorn, Pydantic v2 |
| Veri işleme | pandas, openpyxl, scikit-learn |
| Arayüz | HTML + Vanilla JS + CSS (canlı demo), Node.js `http` (toplu sonuç panosu) |
| Test | pytest, FastAPI TestClient |

## Mimari

```
Misafir yorumu
   │ 1. Parçalama (kural tabanlı, Türkçe zıtlık bağlaçları)
   ▼
Yorum parçaları
   │ 2. Qwen2.5-7B (Ollama) → {"eslesen_vaat_kodlari": [...]}   ← otelin vaat kataloğu
   ▼
Ham vaat kodları
   │ 3. Doğrulama: otel whitelist'i, GEN/DETAY çakışması, en fazla 2 kod
   ▼
Eşleşen parçalar
   │ 4. BERTurk duygu → Pozitif: UYUMLU · Negatif: UYUMSUZ · Nötr: BELİRSİZ
   ▼
JSON cevap / Excel raporları / web arayüzü
```

```
app/
  main.py               FastAPI uygulaması, endpoint'ler, hata yönetimi
  pipeline_service.py   Katalog, Ollama istemcisi, BERTurk (CPU'ya geçiş), uçtan uca analiz
  legacy.py             scripts/01-04'teki fonksiyonları servis içinde yeniden kullanır
  config.py             OTEL_* ortam değişkenleri
  schemas.py            İstek/cevap şemaları
  demo.py               Demo modu: kayıtlı LLM ve duygu cevaplarını geri oynatır
  demo_kayitlari.json   Örnek yorumlar için gerçek sistemden alınmış cevaplar
  static/index.html     Web arayüzü
  static/ornekler.json  Arayüzdeki örnek yorumlar
scripts/
  00_bertturk_finetune.py       BERTurk duygu modelini eğitir
  demo_kayitlari_olustur.py     Demo kayıtlarını gerçek modellerden yeniden üretir
  01_yorum_parcalama.py         Yorumları parçalara ayırır
  02_llm_vaat_eslestirme.py     Parçaları LLM ile vaatlere eşler
  03_soft_dogrulama.py          Katalog dışı kodları ve GEN/DETAY çakışmasını temizler
  04_bertturk_duygu_karar.py    Duygu ve uyum kararı
  05_final_ciktilari_hazirla.py Otel/vaat/kategori Excel özetleri
  06_web_verisi_olustur.py      Sonuç panosu için data.json
data/girdi/aktif_somut_vaatler_final.xlsx   Vaat kataloğu (5 otel, 121 vaat)
outputs/reports/                            BERTurk test metrikleri
tests/                                      Birim, API ve demo modu testleri
web_sunum/                                  Toplu sonuçlar için yerel pano
.github/workflows/tests.yml                 Her push'ta testleri çalıştıran CI
```

## Teknik detaylar

- **Görev ayrıştırma:** Açık uçlu anlamsal eşleştirme üretici LLM'e, kalibre sınıflandırma ise küçük fine-tune edilmiş bir encoder'a bırakılır.
- **JSON kararlılığı:** Ollama `format: json`, `temperature 0.05`, `top_k 20` ve şemayı tarif eden sistem talimatı. Toplu çalıştırmada 6.766 parçanın 6.759'unda (%99,9) beklenen JSON şeması alındı.
- **Halüsinasyonun ölçülmesi:** Toplu çalıştırmada parçaların %7,3'ünde model katalog dışı kod üretti (örn. otel öneki eksik `GEN_YEMEK`); bunlar silinip ayrı sütunda kayıt altına alındı.
- **Türkçe küçük harf dönüşümü:** Python'un `str.lower()` fonksiyonu `İ` harfini birleşik karaktere çevirdiği için servis, duygu modeline girmeden önce `I→ı`, `İ→i` dönüşümünü ayrıca yapar.
- **Yeniden üretilebilir eğitim:** `00_bertturk_finetune.py` stratified train/validation/test ayrımı, sabit seed, isteğe bağlı sınıf ağırlıkları ve tüm hiperparametreleri `metrics.json`'a yazma desteği sunar.

### Sonuçlar

**BERTurk duygu modeli** — 2.499 etiketli Türkçe otel yorumu, 500 örneklik değerlendirme seti (`outputs/reports/bertturk_duygu_clean_like_dataset/`):

| Metrik | Değer |
|---|---|
| Accuracy | 0,856 |
| Macro F1 | 0,823 |
| Weighted F1 | 0,854 |
| F1 (Negatif / Nötr / Pozitif) | 0,918 / 0,647 / 0,904 |

Eğitim ayarları: learning rate 2e-5, 4 epoch, batch 16, AdamW, linear scheduler, fp16, seed 42, NVIDIA RTX 4060 Laptop GPU.

**Toplu analiz (5 pilot otel):** 1.453 yorum → 6.766 parça → 2.689 parça en az bir vaatle eşleşti → 3.284 vaat–yorum eşleşmesi (1.912 uyumlu, 808 uyumsuz, 564 belirsiz). Tek RTX 4060 Laptop GPU'da ortalama 0,75 sn/parça.

## Kurulum ve çalıştırma

Proje Python 3.10 veya üzerini gerektirir. Önce sanal ortamı kurun:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Hızlı başlangıç: demo modu

Ollama, LLM modeli veya BERTurk ağırlıkları gerekmez. Arayüzdeki üç örnek yorum, 5 otelin her biri için gerçek sistemden önceden alınmış LLM eşleştirmeleri ve duygu tahminleriyle analiz edilir. Parçalama, katalog doğrulaması ve uyum kararı normal moddaki kodla canlı hesaplanır.

```bash
# Linux / macOS
OTEL_DEMO=1 uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Windows PowerShell
$env:OTEL_DEMO = "1"; uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Arayüz http://127.0.0.1:8000 adresinde açılır ve üst köşede **DEMO MODU** rozeti görünür. Demo modunda yalnızca örnek yorumlar analiz edilebilir; başka bir metin için `DEMO_KAYIT_YOK` hatası döner. Kayıtlar `scripts/demo_kayitlari_olustur.py` ile gerçek modellerden yeniden üretilebilir.

### Gerçek modellerle çalıştırma

Gereksinimler:

- [Ollama](https://ollama.com) (LLM eşleştirme için; ücretsiz, yerel çalışır, API anahtarı gerekmez)
- Eğitilmiş BERTurk modeli (aşağıya bakın)
- İsteğe bağlı: NVIDIA GPU. Proje 8 GB VRAM'li tek GPU ile geliştirildi; GPU yoksa BERTurk CPU'da çalışır.

GPU ile çalıştırmak için PyTorch'un CUDA sürümünü `requirements.txt`'ten önce ayrıca kurun:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

#### 1. Yerel LLM

```bash
ollama pull qwen2.5:7b-instruct
```

Ollama varsayılan olarak `http://127.0.0.1:11434` adresinde çalışır.

#### 2. BERTurk modeli

Model ağırlıkları (~440 MB) boyutu nedeniyle depoda bulunmaz. Servis modeli varsayılan olarak şu klasörde arar:

```
outputs/models/bertturk_duygu_clean_like_dataset/final_model/
```

Modeli kendi etiketli verinizle (metin ve Negatif/Nötr/Pozitif etiket sütunları) eğitmek için:

```bash
python scripts/00_bertturk_finetune.py --data <etiketli_veri.xlsx> --text-col "Temiz Yorum" --label-col Etiket
```

Model `outputs/models/bertturk_duygu_repro/final_model/`, metrikler `outputs/reports/bertturk_duygu_repro/metrics.json` altına yazılır. Servisin bu modeli kullanması için `OTEL_BERTURK_MODEL_DIR` değişkenini bu klasöre ayarlayın. Tüm seçenekler için `--help`; eğitimden önce yalnızca veri, split ve tokenizer ayarlarını doğrulamak için `--dry-run` kullanılabilir.

Model yoksa servis yine açılır; vaat eşleştirmesi çalışır, duygu alanları boş gelir ve karar `DUYGU_YOK` olarak döner.

#### 3. Servisi başlatma

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Web arayüzü: http://127.0.0.1:8000
- Etkileşimli API belgeleri: http://127.0.0.1:8000/docs

İlk analiz isteği, Ollama modeli belleğe yüklendiği için uzun sürebilir (birkaç saniye ile bir dakika arası); sonraki parçalar GPU'da yaklaşık 0,4 sn sürer.

### Ayarlar

Tüm ayarlar ortam değişkeniyle verilebilir; hiçbiri zorunlu değildir.

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `OTEL_BERTURK_MODEL_DIR` | `outputs/models/bertturk_duygu_clean_like_dataset/final_model` | BERTurk model klasörü |
| `OTEL_CATALOG_PATH` | `data/girdi/aktif_somut_vaatler_final.xlsx` | Vaat kataloğu |
| `OTEL_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama adresi |
| `OTEL_OLLAMA_MODEL` | `qwen2.5:7b-instruct` | Eşleştirme modeli |
| `OTEL_OLLAMA_TIMEOUT` | `60` | Parça başına LLM zaman aşımı (sn) |
| `OTEL_DEVICE` | `auto` | BERTurk cihazı: `auto`, `cuda`, `cpu` |
| `OTEL_MIN_FREE_VRAM_MB` | `1500` | `auto` modunda CUDA için gereken en az boş VRAM |
| `OTEL_CUDA_FP16` | `1` | GPU'da yarı hassasiyet |
| `OTEL_MAX_LENGTH` | `128` | BERTurk en fazla token |
| `OTEL_BATCH_SIZE` | `16` | BERTurk batch boyutu |
| `OTEL_MAX_REVIEW_CHARS` | `5000` | Yorum başına en fazla karakter |
| `OTEL_MAX_SEGMENTS` | `40` | Yorum başına işlenen en fazla parça |
| `OTEL_STRICT_SENTIMENT` | `0` | `1` ise model yokken `/api/analyze` 503 döner |
| `OTEL_DEMO` | `0` | `1` ise Ollama ve BERTurk yerine kayıtlı örnek cevaplar kullanılır |

## Örnek kullanım

Otel kodları: `CLB`, `LUJ`, `RIX`, `SLF`, `SQ`.

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"hotel_id": "RIX", "review_text": "Yemekler çok lezzetliydi. Ama havuz çok kalabalıktı, şezlong bulamadık."}'
```

Örnek cevap (kısaltılmış; süreler model belleğe yüklendikten sonraki bir istekten):

```json
{
  "hotel_id": "RIX",
  "parca_sayisi": 2,
  "karar_ozeti": {"UYUMLU": 1, "UYUMSUZ": 1, "BELIRSIZ": 0, "DUYGU_YOK": 0},
  "segmentler": [
    {
      "parca_metni": "Ama havuz çok kalabalıktı, şezlong bulamadık.",
      "eslesen_vaatler": [{"vaat_id": "RIX_GEN_HAVUZ", "seviye": "GEN", "kategori": "havuz"}],
      "katalog_disi_kodlar": [],
      "duygu": "Negatif",
      "duygu_guven": 0.96,
      "karar": "UYUMSUZ"
    }
  ],
  "sure_sn": {"parcalama": 0.0001, "llm": 1.119, "duygu": 0.03, "toplam": 1.152}
}
```

## API

| Metot | Yol | Açıklama |
|---|---|---|
| `GET` | `/` | Web arayüzü |
| `GET` | `/api/health` | Servis, Ollama ve BERTurk durumu (`ok` / `kisitli`), demo modu bilgisi |
| `GET` | `/api/hotels` | Katalogdaki oteller ve vaat sayıları |
| `POST` | `/api/analyze` | `{"hotel_id", "review_text"}` → parçalar, eşleşen vaatler, filtrelenen kodlar, duygu, karar, süreler |

Hatalar `{"hata": {"kod": ..., "mesaj": ...}}` biçiminde döner: bilinmeyen otel `404`, geçersiz istek ya da demo modunda kaydı olmayan yorum `422`, Ollama kapalı ya da zaman aşımı `503`.

## Toplu analiz hattı

`scripts/01`–`06` dosyaları misafir yorumu veri setini sırayla işler. Yorum verileri platform verisi olduğu için depoda yer almaz; `data/girdi/aktif_oteller_yorumlar.csv` dosyası `global_yorum_id`, `otel_adi`, `yorum_metni` sütunlarıyla sağlandığında hat proje kök klasöründen çalıştırılır:

```bash
python scripts/01_yorum_parcalama.py
python scripts/02_llm_vaat_eslestirme.py
python scripts/03_soft_dogrulama.py
python scripts/04_bertturk_duygu_karar.py
python scripts/05_final_ciktilari_hazirla.py
python scripts/06_web_verisi_olustur.py
```

Ara çıktılar `outputs/calisma/`, Excel özetleri `outputs/final/` altına yazılır. Sonuç panosu için:

```bash
cd web_sunum
node server.js   # http://127.0.0.1:5173
```

Ayrıntılar: [`scripts/README_KOD_AKISI.md`](scripts/README_KOD_AKISI.md).

## Testler

```bash
python -m pytest tests
```

29 test bulunur ve Ollama, GPU ya da model ağırlığı gerektirmez. Testler her push'ta GitHub Actions ile de çalışır (`.github/workflows/tests.yml`). Kapsam:

- Yorum parçalama, JSON çözümleme, katalog whitelist'i ve GEN/DETAY temizliği
- Türkçe küçük harf dönüşümü
- VRAM yetersizliği ve CUDA bellek hatasında CPU'ya geçiş
- Sahte Ollama ve duygu modeliyle `/api/hotels` ve `/api/analyze` uçtan uca akışı, 404/422/503 hata kodları
- Demo modu: kayıtların tüm otel ve örnekleri kapsaması, dış servise istek atılmaması, kaydı olmayan yorumda `422`

## Yol haritası

- Vaat–yorum ilişkisini doğal dil çıkarımı (NLI) olarak modellemek: *destekliyor / çelişiyor / bahsetmiyor*
- Vaatleri otel tanıtım belgelerinden (fact sheet) LLM ile yapılandırılmış biçimde otomatik çıkarmak
- Aday vaat bulmayı metin gömme (embedding) modeliyle yapmak
- Elle etiketlenmiş bir vaat–yorum test seti oluşturup eşleştirme doğruluğunu ölçmek
- LoRA/QLoRA ile ince ayarlanmış küçük bir modeli büyük modellerle doğruluk ve maliyet açısından karşılaştırmak
- Vaat bazında güven aralıklı uyum oranı hesaplamak
- Eğitilmiş modeli Hugging Face Hub'da yayımlamak
