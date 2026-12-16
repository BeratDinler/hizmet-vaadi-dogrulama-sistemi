"""BERTurk 3 sinifli duygu modeli - yeniden uretilebilir fine-tuning scripti.

Ozellikler:
  - Hugging Face Trainer, dbmdz/bert-base-turkish-cased (degistirilebilir)
  - Stratified train/test (+ istege bagli stratified validation) ayrimi, sabit seed
  - Tum hiperparametreler CLI argumani; hepsi metrics.json'a yazilir
  - Istege bagli dengeli sinif agirliklari (weighted cross-entropy)
  - Ayni ön isleme: 04_bertturk_duygu_karar.duygu_temizligi (+ Turkce-farkinda kucuk harf)
  - Mevcut modeli korur: varsayilan cikti klasoru farklidir, --overwrite olmadan uzerine yazmaz
  - Egitim bitince checkpoint klasorleri silinir (yalniz final_model kalir)

Ornek:
  python scripts/00_bertturk_finetune.py --dry-run
  python scripts/00_bertturk_finetune.py --epochs 4 --lr 2e-5 --batch-size 16 --class-weights balanced
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import platform
import random
import shutil
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJE_KLASORU = Path(__file__).resolve().parents[1]
VARSAYILAN_VERI = PROJE_KLASORU / "data" / "girdi" / "2500-duygu-etiketli.xlsx"
MEVCUT_MODEL = PROJE_KLASORU / "outputs" / "models" / "bertturk_duygu_clean_like_dataset"
TERCIH_EDILEN_SIRA = ["Negatif", "Nötr", "Pozitif"]


# ----------------------------------------------------------------------------- argumanlar
def argumanlari_al(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BERTurk duygu modelini yeniden uretilebilir sekilde fine-tune eder.")
    g = p.add_argument_group("veri")
    g.add_argument("--data", type=Path, default=VARSAYILAN_VERI, help="Etiketli veri (.xlsx veya .csv)")
    g.add_argument("--text-col", default="Temiz Yorum")
    g.add_argument("--label-col", default="Etiket")
    g.add_argument("--preprocess", choices=["clean_like_dataset", "none"], default="clean_like_dataset")
    g.add_argument("--drop-duplicates", action=argparse.BooleanOptionalAction, default=True,
                   help="Ayni metinli satirlari at (train/test sizintisini onler)")
    g.add_argument("--test-size", type=float, default=0.2)
    g.add_argument("--val-size", type=float, default=0.1,
                   help="Train kismindan ayrilan validation orani (0 = validation yok, son epoch modeli kullanilir)")

    m = p.add_argument_group("model ve egitim")
    m.add_argument("--model-name", default="dbmdz/bert-base-turkish-cased")
    m.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=2e-5)
    m.add_argument("--epochs", type=float, default=4)
    m.add_argument("--batch-size", type=int, default=16, help="Cihaz basina train batch boyutu")
    m.add_argument("--eval-batch-size", type=int, default=32)
    m.add_argument("--grad-accum", type=int, default=1)
    m.add_argument("--max-length", type=int, default=128)
    m.add_argument("--weight-decay", type=float, default=0.01)
    m.add_argument("--warmup-ratio", type=float, default=0.1)
    m.add_argument("--class-weights", choices=["none", "balanced"], default="none")
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--fp16", choices=["auto", "on", "off"], default="auto", help="auto: CUDA varsa acik")

    o = p.add_argument_group("cikti")
    o.add_argument("--output-dir", type=Path, default=PROJE_KLASORU / "outputs" / "models" / "bertturk_duygu_repro")
    o.add_argument("--report-dir", type=Path, default=None, help="Varsayilan: outputs/reports/<output-dir adi>")
    o.add_argument("--keep-checkpoints", action="store_true")
    o.add_argument("--overwrite", action="store_true", help="Var olan cikti klasorunun uzerine yaz")
    o.add_argument("--dry-run", action="store_true",
                   help="Veri, split, tokenizer ve TrainingArguments'i dogrula; model indirme/egitim yapma")
    a = p.parse_args(argv)
    if a.report_dir is None:
        a.report_dir = PROJE_KLASORU / "outputs" / "reports" / a.output_dir.name
    if not 0 < a.test_size < 1:
        p.error("--test-size 0 ile 1 arasinda olmali")
    if not 0 <= a.val_size < 1:
        p.error("--val-size 0 ile 1 arasinda olmali")
    return a


# ----------------------------------------------------------------------------- yardimcilar
def seed_sabitle(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def turkce_kucuk_harf(metin: str) -> str:
    return str(metin or "").replace("I", "ı").replace("İ", "i").lower()


def temizleyici_al(mod: str):
    if mod == "none":
        return lambda s: str(s or "").strip()
    yol = PROJE_KLASORU / "scripts" / "04_bertturk_duygu_karar.py"
    spec = importlib.util.spec_from_file_location("legacy_04_duygu", yol)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return lambda s: modul.duygu_temizligi(turkce_kucuk_harf(s))


def veri_oku(a: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    if not a.data.exists():
        raise SystemExit(f"HATA: Veri dosyasi yok: {a.data}")
    df = pd.read_excel(a.data) if a.data.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(a.data, encoding="utf-8-sig")
    eksik = [k for k in (a.text_col, a.label_col) if k not in df.columns]
    if eksik:
        raise SystemExit(f"HATA: Veride kolon yok: {eksik}. Mevcut kolonlar: {list(df.columns)}")
    df = df[[a.text_col, a.label_col]].rename(columns={a.text_col: "metin", a.label_col: "etiket"})
    ham = len(df)
    df = df.dropna()
    df["etiket"] = df["etiket"].astype(str).map(lambda s: unicodedata.normalize("NFC", s.strip()))
    temizle = temizleyici_al(a.preprocess)
    df["metin"] = df["metin"].astype(str).map(temizle)
    df = df[df["metin"].str.len() > 0]
    tekrar = int(df.duplicated("metin").sum())
    if a.drop_duplicates:
        df = df.drop_duplicates("metin")
    df = df.reset_index(drop=True)
    ozet = {
        "dataset_path": str(a.data),
        "raw_row_count": ham,
        "row_count": len(df),
        "duplicate_texts_found": tekrar,
        "duplicates_dropped": bool(a.drop_duplicates),
        "label_counts": df["etiket"].value_counts().to_dict(),
        "preprocess_mode": a.preprocess,
    }
    return df, ozet


def etiket_sirasi(etiketler: list[str]) -> list[str]:
    kume = set(etiketler)
    if kume == set(TERCIH_EDILEN_SIRA):
        return list(TERCIH_EDILEN_SIRA)
    return sorted(kume)


def ayir(df: pd.DataFrame, a: argparse.Namespace):
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(df, test_size=a.test_size, stratify=df["y"], random_state=a.seed)
    val = None
    if a.val_size > 0:
        train, val = train_test_split(train, test_size=a.val_size, stratify=train["y"], random_state=a.seed)
    return train.reset_index(drop=True), (val.reset_index(drop=True) if val is not None else None), test.reset_index(drop=True)


class EncodedDataset:
    """Trainer'in bekledigi minimal torch Dataset (datasets kutuphanesi gerekmez)."""

    def __init__(self, enc, labels):
        self.enc, self.labels = enc, list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


def sinif_agirliklari(y: np.ndarray, n: int) -> list[float]:
    from sklearn.utils.class_weight import compute_class_weight

    return compute_class_weight("balanced", classes=np.arange(n), y=y).tolist()


def warmup_adimi(a: argparse.Namespace, n_train: int) -> int:
    """warmup_ratio'yu surumden bagimsiz warmup_steps'e cevirir (warmup_ratio v5'te deprecated)."""
    adim_epoch = math.ceil(n_train / (a.batch_size * a.grad_accum))
    return int(math.ceil(a.warmup_ratio * adim_epoch * a.epochs))


def training_args_olustur(a: argparse.Namespace, fp16: bool, val_var: bool, n_train: int):
    from transformers import TrainingArguments

    strateji = "epoch" if val_var else "no"
    istenen = {
        "output_dir": str(a.output_dir / "checkpoints"),
        "learning_rate": a.learning_rate,
        "num_train_epochs": a.epochs,
        "per_device_train_batch_size": a.batch_size,
        "per_device_eval_batch_size": a.eval_batch_size,
        "gradient_accumulation_steps": a.grad_accum,
        "weight_decay": a.weight_decay,
        "warmup_steps": warmup_adimi(a, n_train),
        "seed": a.seed,
        "data_seed": a.seed,
        "fp16": fp16,
        "logging_steps": 25,
        "save_strategy": strateji,
        "save_total_limit": 1,
        "load_best_model_at_end": val_var,
        "metric_for_best_model": "f1_macro" if val_var else None,
        "greater_is_better": True if val_var else None,
        "report_to": "none",
    }
    imza = set(inspect.signature(TrainingArguments.__init__).parameters)
    # transformers 4.x 'evaluation_strategy', 4.41+/5.x 'eval_strategy' kullanir
    istenen["eval_strategy" if "eval_strategy" in imza else "evaluation_strategy"] = strateji
    kullanilan = {k: v for k, v in istenen.items() if k in imza and v is not None}
    atlanan = sorted(set(istenen) - set(kullanilan))
    return TrainingArguments(**kullanilan), kullanilan, atlanan


def metrik_hesapla(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    tahmin = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, tahmin), "f1_macro": f1_score(labels, tahmin, average="macro")}


def trainer_sinifi(agirliklar: list[float] | None):
    import torch
    from transformers import Trainer

    if agirliklar is None:
        return Trainer

    class AgirlikliTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            w = torch.tensor(agirliklar, dtype=outputs.logits.dtype, device=outputs.logits.device)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
            return (loss, outputs) if return_outputs else loss

    return AgirlikliTrainer


def cikti_klasorlerini_hazirla(a: argparse.Namespace) -> None:
    hedef = a.output_dir.resolve()
    if hedef == MEVCUT_MODEL.resolve() or MEVCUT_MODEL.resolve() in hedef.parents:
        if not a.overwrite:
            raise SystemExit(f"HATA: {hedef} mevcut egitilmis model klasoru. Korumak icin farkli --output-dir verin.")
    for klasor in (a.output_dir, a.report_dir):
        if klasor.exists() and any(klasor.iterdir()) and not a.overwrite:
            raise SystemExit(f"HATA: {klasor} bos degil. Uzerine yazmak icin --overwrite kullanin.")


# ----------------------------------------------------------------------------- ana akis
def main(argv: list[str] | None = None) -> None:
    a = argumanlari_al(argv)
    import torch
    import transformers
    from sklearn.metrics import classification_report, confusion_matrix
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer

    seed_sabitle(a.seed)
    transformers.set_seed(a.seed)

    df, veri_ozeti = veri_oku(a)
    etiketler = etiket_sirasi(df["etiket"].unique().tolist())
    label2id = {e: i for i, e in enumerate(etiketler)}
    id2label = {i: e for e, i in label2id.items()}
    df["y"] = df["etiket"].map(label2id)
    train, val, test = ayir(df, a)
    agirliklar = sinif_agirliklari(train["y"].to_numpy(), len(etiketler)) if a.class_weights == "balanced" else None

    cuda = torch.cuda.is_available()
    fp16 = cuda if a.fp16 == "auto" else a.fp16 == "on"
    if fp16 and not cuda:
        print("UYARI: CUDA yok, fp16 kapatildi.")
        fp16 = False
    args, kullanilan_args, atlanan_args = training_args_olustur(a, fp16, val is not None, len(train))

    print(f"Veri: {veri_ozeti['row_count']} satir | etiketler: {label2id}")
    print(f"Split: train={len(train)} val={0 if val is None else len(val)} test={len(test)} (stratified, seed={a.seed})")
    if agirliklar:
        print(f"Sinif agirliklari: {dict(zip(etiketler, [round(w, 3) for w in agirliklar]))}")
    if atlanan_args:
        print(f"Bu transformers surumunde desteklenmeyen/atlanan TrainingArguments: {atlanan_args}")

    tokenizer = AutoTokenizer.from_pretrained(a.model_name)

    def kodla(parca: pd.DataFrame) -> EncodedDataset:
        enc = tokenizer(parca["metin"].tolist(), truncation=True, max_length=a.max_length)
        return EncodedDataset(enc, parca["y"])

    train_ds, test_ds = kodla(train), kodla(test)
    val_ds = kodla(val) if val is not None else None
    uzunluk = [len(x) for x in train_ds.enc["input_ids"]]
    kesilen = sum(1 for u in uzunluk if u >= a.max_length)
    print(f"Token uzunlugu (train): medyan={int(np.median(uzunluk))}, max={max(uzunluk)}, max_length'te kesilen={kesilen}")

    if a.dry_run:
        print("DRY-RUN tamam: veri, split, tokenizer ve TrainingArguments gecerli. Model indirilmedi, egitim yapilmadi.")
        return

    cikti_klasorlerini_hazirla(a)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    a.report_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model_name, num_labels=len(etiketler), id2label=id2label, label2id=label2id
    )
    trainer_kw = dict(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrik_hesapla,
    )
    imza = set(inspect.signature(Trainer.__init__).parameters)
    trainer_kw["processing_class" if "processing_class" in imza else "tokenizer"] = tokenizer
    trainer = trainer_sinifi(agirliklar)(**trainer_kw)

    basla = time.perf_counter()
    egitim = trainer.train()
    egitim_suresi = time.perf_counter() - basla

    tahmin = trainer.predict(test_ds)
    y_true = tahmin.label_ids
    y_pred = np.argmax(tahmin.predictions, axis=-1)
    rapor = classification_report(y_true, y_pred, labels=list(range(len(etiketler))), target_names=etiketler,
                                  output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(etiketler))))

    final_dir = a.output_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    if not a.keep_checkpoints:
        shutil.rmtree(a.output_dir / "checkpoints", ignore_errors=True)

    pd.DataFrame(rapor).T.to_csv(a.report_dir / "classification_report.csv", encoding="utf-8-sig")
    pd.DataFrame(cm, index=etiketler, columns=etiketler).to_csv(a.report_dir / "confusion_matrix.csv", encoding="utf-8-sig")

    hparams = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    metrics = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": a.model_name,
        "preprocess_mode": a.preprocess,
        "device": torch.cuda.get_device_name(0) if cuda else "CPU",
        "accuracy": rapor["accuracy"],
        "precision_macro": rapor["macro avg"]["precision"],
        "recall_macro": rapor["macro avg"]["recall"],
        "f1_macro": rapor["macro avg"]["f1-score"],
        "precision_weighted": rapor["weighted avg"]["precision"],
        "recall_weighted": rapor["weighted avg"]["recall"],
        "f1_weighted": rapor["weighted avg"]["f1-score"],
        "per_class": {e: rapor[e] for e in etiketler},
        "confusion_matrix": {"labels": etiketler, "matrix": cm.tolist()},
        "hyperparameters": hparams,
        "training_arguments_used": kullanilan_args,
        "training_arguments_skipped": atlanan_args,
        "class_weights": dict(zip(etiketler, agirliklar)) if agirliklar else None,
        "split": {"strategy": "stratified", "seed": a.seed, "train": len(train),
                  "validation": 0 if val is None else len(val), "test": len(test)},
        "label2id": label2id,
        "dataset_summary": veri_ozeti,
        "training": {"runtime_sec": round(egitim_suresi, 1), "global_step": egitim.global_step,
                     "train_loss": egitim.training_loss,
                     "best_checkpoint_metric": getattr(trainer.state, "best_metric", None)},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__, "transformers": transformers.__version__,
                        "cuda": torch.version.cuda if cuda else None},
        "final_model_dir": str(final_dir),
    }
    (a.report_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test accuracy={metrics['accuracy']:.4f} macro-F1={metrics['f1_macro']:.4f}")
    print(f"Model: {final_dir}\nRapor: {a.report_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
