# Kod Akisi

Bu klasordeki scriptler toplu (batch) analiz hattini adim adim calistirir. `00_bertturk_finetune.py` duygu modelini egitir; `01`-`06` analiz hattidir.

## Sirali Akis

1. `01_yorum_parcalama.py`
   - Ham yorumlari okur.
   - Yuzeysel temizlik yapar.
   - Yorumlari parcalara ayirir.
   - Cikti: `outputs/calisma/01_yorum_parcalari.csv`

2. `02_llm_vaat_eslestirme.py`
   - Yorum parcalarini yerel Ollama LLM modeline gonderir.
   - Her parca icin aday vaat kodlarini alir.
   - Cikti: `outputs/calisma/02_llm_ham_eslesme.csv`

3. `03_soft_dogrulama.py`
   - LLM ham kodlarini minimal katalog kontrolunden gecirir.
   - Katalog disi kodlari siler.
   - Ayni ailede GEN ve DETAY birlikte gelirse GEN kodunu cikarir.
   - Cikti: `outputs/calisma/03_soft_dogrulanmis_eslesme.csv`

4. `04_bertturk_duygu_karar.py`
   - Eslesen yorum parcalarina BERTurk duygu modeli uygular.
   - Pozitif/Negatif/Notr sonucuna gore UYUMLU/UYUMSUZ/BELIRSIZ karari verir.
   - Cikti: `outputs/calisma/04_duygu_karar.csv`

5. `05_final_ciktilari_hazirla.py`
   - Calisma ciktilarindan final Excel tablolarini uretir.
   - Cikti: `outputs/final/`

6. `06_web_verisi_olustur.py`
   - Final CSV dosyalarindan web arayuzunun kullandigi `data.json` dosyasini uretir.
   - Cikti: `web_sunum/data.json`

## Not

BERTurk model agirliklari boyutu nedeniyle depoda yer almaz. `04_bertturk_duygu_karar.py` calistirilmadan once model `outputs/models/bertturk_duygu_clean_like_dataset/final_model/` altina konmalidir ya da `00_bertturk_finetune.py` ile yeniden egitilmelidir.
