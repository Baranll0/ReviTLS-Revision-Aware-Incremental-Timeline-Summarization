# natural2: sistemin görmediği gerçek düzeltmeler

24.12.2026'da, ENTITIES haberlerinden hiçbiri okunmadan yazıldı. Amaç: v4.1 kurallarını, onlara bakılarak yazılmamış vakalarda sınamak.

**Kaynak.** ENTITIES (Gholipour Ghalandari ve Ifrim, ACL 2020): 47 konu, Guardian haberleri. Bağlantı: `github.com/complementizer/news-tls` README'si.

**Dışarıda kalanlar.** `Bashar_al-Assad` ve `Michael_Jackson` konuları (T17/Crisis ile çakışır). Öteki konularda da BP sızıntısı, 2009 gribi, Irak (T17), Haiti, 2008 finans krizi ve 2011-2013 Mısır, Libya, Suriye, Yemen olayları.

**Dondurulan sistem.** Kod `f5fc579`, ayar `configs/revitls_fast_v41.yaml`. Haberler okunduktan sonra kural, temizleyici ya da eşik değişmez. Değişirse bu test de geliştirme verisi olur.

**Vaka seçimi.**
1. Adaylar, düzeltme anlatan cümlelerin (revised, corrected, not X as first reported, down from, up from an earlier estimate...) bütün konularda aranmasıyla toplanır.
2. Düzeltme: TEK olayın bir niceliği önce bir değerle verilmiş, sonra başka değerle değiştirilmiştir. Her değer en az bir ayrı haberde geçmelidir. Artan toplamlar düzeltme değildir.
3. Akış `natural.py` içindeki `build_natural_suite` kurallarıyla, değiştirilmeden kurulur.
4. Kontroller düzeltmeler kadar olur ve grafın bağlayabileceği türden seçilir: her tarihte doğru kalan artan toplamlar, "a further N" ekleri, aynı türden iki ayrı olay. İki değer de çizelgede kalmalıdır.
5. Şüpheli vakalar, hiçbir sistem çalıştırılmadan, nedeniyle birlikte listelenir.
6. Vaka listesi commit edilene kadar hiçbir sistem (grafsız sürüm ve kusursuz okuyucu dahil) bu akışlarda çalıştırılmaz.

**Boyut.** Hedef 25-30 düzeltme ve benzer sayıda kontrol. McNemar için en az 6-0 fark gerekir. Tarama 15'ten az düzeltme verirse tanım genişletilmez; sonuç "güç yetersiz" diye raporlanır.

**Başarı ölçütü.** Esas satır "Fast + Z3". (1) Hem grafsız sürümden hem LLM-TLS (7B)'den fazla düzeltme çözer, iki farkta da McNemar p < 0,05. (2) Şüpheliler çıkarılınca da ikisinden fazla çözer. (3) Grafsız sürüme göre en fazla 1 kontrol kaybeder. Z3 için aynı ölçüt ağırlıklı oylamaya karşı uygulanır. Tutmazsa "kanıtlanamadı" yazılır.

**Koşu.** 5080'de bir kez, ayrı adla (`natural2`). `chains` ve `multisource` için raporlanacak v4.1 sayısı yeni tohumla alınır; 20261229'un hataları incelendi.

## Tarama sonucu (24.12.2026, hiçbir sistem çalıştırılmadan)

45 konu, iki kalıp ailesiyle tarandı (yaklaşık 1.500 aday cümle). Her değerin ayrı bir haberde geçmesi şartını **12 düzeltme** karşıladı; 4'ü şüpheli olarak işaretlendi (`DOUBTFUL2`). 12 kontrol eklendi: 2 artan toplam, 10 aynı türden iki ayrı olay. Liste: `src/revitls/revisions/natural2.py`.

12 < 15 olduğu için yukarıdaki kural geçerli: sonuç ne çıkarsa çıksın **"güç yetersiz"** diye raporlanır, kanıt sayılmaz. Nedeni verinin yapısı: konular kişilere göre toplanmış, bir olay çoğu zaman tek haberde geçiyor.

**Koşu öncesi ek (24.12.2026, yine hiçbir sistem çalıştırılmadan).** Listeyi okurken üç eksik görüldü: `germany_refugees` kalıbı "half a million" ifadesini de yeni değer sayıyordu (düzeltildi), `samarra_toll` şüphelilere eklendi (şimdi 5), 3 artan toplam kontrolü eklendi (şimdi 15 kontrol). Liste bundan sonra kapalıdır. Kontrollerin 10'u adları farklı olaylardır; grafın bunları bağlaması zaten beklenmez, bu yüzden "en fazla 1 kontrol kaybı" ölçütü esas olarak 5 artan toplam için anlamlıdır.

**İkinci ve son ek (24.12.2026, yine koşudan önce).** İki Florida kontrolü çıkarıldı: aynı oy farkı serisinin bir adımı `florida_margin` içinde düzeltme sayılıyor, başka bir adımını kontrol saymak çelişkiydi. `germany_refugees` şüphelilere eklendi. Son liste: 12 düzeltme (6'sı şüpheli), 13 kontrol (3'ü artan toplam). "En fazla 1 kontrol kaybı" ölçütü 3 artan toplam için anlamlıdır.

## ENTITIES çizelge testi (24.12.2026, ayrılmış konulara bakılmadan önce yazıldı)

- Konular alfabetik sırada: çift sıradakiler (0, 2, ...; 23 konu) v4.2'yi geliştirmek için kullanıldı, tek sıradakiler (22 konu) ayrıldı. v4.1'in grafsız puanı daha önce 45 konunun hepsinde ölçülmüştü; v4.2 ayrılmış yarıda hiç çalıştırılmadı.
- v4.2 ayrılmış yarıda bir kez ölçülür (`scripts/eval_selection.py --suite entities --half odd`). Esas ölçü Date-F1, v4.2 ile v4.1 farkı; sonuç ne çıkarsa çıksın yazılır ve ayar değiştirilmez.
- 5080'de LLM-TLS ve CHRONOS ile kıyas, sırası `4k+1` olan 11 konuda yapılır (hepsi ayrılmış yarıdan). Konu listesi sonuçlara bakılmadan bu kuralla belirlendi.
