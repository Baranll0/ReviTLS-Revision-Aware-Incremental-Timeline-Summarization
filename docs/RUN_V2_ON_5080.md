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

## Adımlar

```powershell
git fetch
git checkout v2-hiz
powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage check
powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage calibrate
powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage tune
```

1. `calibrate` tablosunda "should merge" satırı `sibling_sim` üstünde, "must not merge" satırı altında kalmalı. Kalmıyorsa
   eşiği `configs/hybrid_revitls_v2*.yaml` içinde değiştirip commit edin, sonra `tune` koşun.
2. `tune` yedi koşudur. Eski koşuda bir ReviTLS koşusu yaklaşık 17 dakika sürdü, yani toplam yaklaşık 2 saat. Zararlı çıkan
   ayarı `hybrid_revitls_v2.yaml` ve `hybrid_revitls_v2_parallel.yaml` içinde kapatıp commit edin.
3. v2 kesinleşince `-Stage report` (ikinci tohum, bir kez; yaklaşık 45 dakika) ve `-Stage t17` koşun. Bundan sonra ayar değiştirmeyin.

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
