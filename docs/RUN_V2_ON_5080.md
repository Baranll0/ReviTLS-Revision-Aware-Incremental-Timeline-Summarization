# ReviTLS v2'yi RTX 5080'de koşma

v2, makaledeki dondurulmuş sistemin (`configs/hybrid_revitls.yaml`) üstüne beş ayar ekler. Bu betik `outputs/final`
klasörüne dokunmaz; bütün çıktılar `outputs/v2` altına yazılır.

| Ayar | Ne yapar | Tek başına ayar dosyası |
|---|---|---|
| Sıkı sonda | Sıradan günlük haberin düzeltme sanılmasını azaltır | `_v2_probe` |
| Tek çağrı | Üç ayrı 14B sorusu yerine tek soru | `_v2_single` |
| Modelsiz sorgu | Kanıt arama sorgusunu 14B'siz kurar | `_v2_lexical` |
| Gerekçesiz karar | 14B karar alanlarından sonra durur | `_v2_norationale` |
| Kardeş birleştirme | Eski bilgiyi taşıyan kopyayı düzeltilmiş duruma katar | `_v2_siblings` |

## Durum (23.12.2026)

`check`, `calibrate` ve `tune` koşuldu. Kesinleşen sürüm `configs/hybrid_revitls_v2_final.yaml`: **kardeş birleştirme +
modelsiz sorgu + gerekçesiz karar**. Tek çağrı 9 tarih düzeltmesi kaybettirdiği için, sıkı sonda 110 vakanın hiçbirini
değiştirmediği için çıkarıldı. `hybrid_revitls_v2.yaml` beş ayarın birlikte olduğu eski denemedir, `tune` kaydı için duruyor.

`confirm`, `report` ve `t17` de tamamlandı; sonuçlar `README.md` içinde. **Sıradaki: `compare` ve `timing`** (komutlar README'de).

Tamamlanan `confirm` adımı:

```powershell
git pull
powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage confirm
```

Üçlü birlikte hiç koşulmadığı için `confirm` onu tune tohumunda bir kez dener (yaklaşık 15 dakika). Negatifler 30/30 ve
pozitifler en az 53/80 ise `report`a geçin; değilse durun, ayarlara yeniden bakılacak.

## Adımlar (baştan kurulum için)

```powershell
git fetch
git checkout v2-hiz
powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage check
powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage calibrate
powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage tune
```

1. `calibrate` tablosunda "should merge" satırı `sibling_sim` üstünde, "must not merge" satırı altında kalmalı. Kalmıyorsa
   eşiği `configs/hybrid_revitls_v2*.yaml` içinde değiştirip commit edin, sonra `tune` koşun.
2. `tune` yedi koşudur, 23.12.2026'da yaklaşık 2 saat sürdü.
3. `confirm` geçince `-Stage report` (ikinci tohum, bir kez; yaklaşık 45 dakika) ve `-Stage t17` koşun. Bundan sonra ayar
   değiştirmeyin.

Ayar dosyası değiştikten sonra aynı çıktı dosyasıyla devam edilmek istenirse betik durur; eski dosyayı silin ya da taşıyın.

`t17`, `outputs\.llm_deterministic_cache.jsonl` duruyorsa 7B çıkarımlarını oradan alır (bu yüzden 7B komutları değiştirilmedi).
Kaydedilen süre, önbellekten gelen çağrıları ilk ölçülen süreleriyle sayar. Karşılaştırılacak eski değerler
`outputs/final/summary.json` içindeki "ReviTLS (Dual-Scale)" satırlarıdır.

## Paralel çıkarım (yalnızca süre ölçümü)

Ollama'yı kapatıp `OLLAMA_NUM_PARALLEL=4` ile yeniden başlatın, sonra `-Stage parallel` koşun. `ollama ps` çıktısında modeller
"100% GPU" değilse bellek yetmiyordur; sonuç geçersizdir. LLM-TLS paralel koşulmadığı için bu süre onunla karşılaştırılmaz.

## Raporlarken

- Yeni tohum, tek tek vakalara uydurmayı önler; ama test aynı üreticiden gelir. "Yeni tohum, aynı üretici" diye yazın.
- Makaledeki 43/80 eski tohuma aittir. v2 yalnızca aynı tohumdaki `frozen` koşusuyla karşılaştırılır.
