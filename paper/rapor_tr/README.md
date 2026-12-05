# TÜBİTAK 2204-A Türkçe proje raporu

`rapor_tr.tex`, `../main.tex`'teki İngilizce makalenin çevirisi değil, 2204-A
Proje Yazım Şablonuna göre yeniden yazılmış hâlidir. Tek PDF: `rapor_tr.pdf`.

## Sayılar elle yazılmaz

`scripts/25_rapor_tr_assets.py`, `scripts/11_paper_assets.py`'nin ürettiği
`../generated/numbers.tex` ve `tab_*.tex` dosyalarını Türkçe biçime çevirir
(ondalık virgül, binlik nokta, `%` başta, `50k` → `50 bin`, tablo başlıkları)
ve `generated/` klasörüne yazar; Türkçe şekilleri aynı CSV'lerden çizer
(`figures/`). İngilizce bir tablo başlığı değişirse ya da çevrilmemiş bir kelime
kalırsa script hata verir. `tests/test_rapor_tr.py` dosyaların eşzamanlı
olduğunu kontrol eder.

Elle yazılanlar (bilerek): deney girdileri (hata modeli, itki sınırı, tohum
aralıkları, 1000 km, 10.000 km), hiperparametre tablosu, test toleransı
(30 günde 1 m), iş-zaman çizelgesindeki aylar (kod deposu geçmişinden).

## Derleme

```bash
make rapor      # 11_paper_assets.py + 25_rapor_tr_assets.py + latexmk -lualatex
```

Gerekenler: LuaLaTeX, biber, biblatex-apa, babel-turkish, TeX Gyre Termes Math.
Yazı tipi Times New Roman'dır; kurulu değilse ölçüleri birebir aynı olan
Liberation Serif kullanılır (sayfa düzeni değişmez). Kaynakça APA 7
(`biblatex-apa`); `turkish-apa.lbx` APA'ya özgü dizgileri Türkçeleştirir.
`kaynaklar.bib`, `../references.bib` ile aynı kaynaklardır (APA için cümle
düzeninde başlıklar) artı `hochreiter1997`, `kalman1960`.

## Biçim kuralları (2027 çağrısı 4.1.11, 4.2.4–4.2.6; Proje Yazım Şablonu)

Türkçe, tek PDF; tüm başlıklar dahil 2–20 sayfa; özet 150–250 kelime, kaynaksız;
en fazla 5 anahtar kelime; proje adı ≤15 kelime; Times New Roman 12 punto
(tablolar, şekil yazıları ve şekil içi metin dahil), tek satır aralığı, her
kenarda 2,5 cm, iki yana yaslı; bölüm sırası Özet, Amaç, Giriş, Yöntem, Proje
İş-Zaman Çizelgesi, Bulgular, Sonuç ve Tartışma, Öneriler, Kaynaklar (APA),
Ekler (20 sayfanın içinde); kurum, firma, marka öne çıkarılmaz.

Teslimden önce kırmızı **TODO**'ları doldur: depo bağlantısı, yapay zekâ
kullanım beyanı. (Proje ana/tematik alanı raporda dolu: Fizik / Havacılık ve
Uzay Bilimleri.)
