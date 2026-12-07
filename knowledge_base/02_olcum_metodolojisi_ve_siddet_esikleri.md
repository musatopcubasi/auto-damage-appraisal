# Ölçüm Metodolojisi, Resmî Fiziksel Kurallar ve 2D Görüntü Analizi Eşik Farkı

Bu doküman, sigorta mevzuatındaki **fiziksel ölçüm kuralları (`cm` / `mm` / `dm²`)** ile yapay zekâ görüntü işleme katmanımızın (`app/vision.py`) ürettiği **2D piksel alan oranları (`%`)** arasındaki sınırı açıkça tanımlar.

---

## Resmî Fiziksel Ölçüm Kuralları (cm / mm) vs. 2D Görüntü Analizi Proxy Farkı
* **ÖNEMLİ SINIR:** Türkiye'deki resmî sigorta mevzuatında `%5` veya `%20` gibi **yüzdelik görüntü eşikleri bulunmaz**. Farklı kaynaklardaki sayısal eşiklerin niteliği birbirinden ayrıdır:
  * **Sözleşmesel Mini Onarım Limitleri:** `5 cm PDR`, `10 cm DR`, `20–30 cm PR`, `1–10 cm ön cam` (poliçeye bağlıdır).
  * **Üretici / Sektörel Teknik Kılavuzlar:** `6 mm lastik sırt deliği` (teknik tamir sınırı), `300 µm` (belirli radarlı araçlarda üretici tampon boya kalınlığı sınırı).
  * **AZT Boya Standardı:** `K3` plastik tamir boyası tanımındaki **derinlik ≤ 1 mm** ve büyük plastik parçalarda **≤ %15 yüzey** ölçüsü, **tampon çatlak kaynağı veya zorunlu değişim eşiği değil**, yalnızca yüzeysel çizik/aşınma için K3 tamir boyama tanımıdır.
* Tek bir 2D fotoğraftan kamera mesafesi ve derinlik kalibrasyonu olmadan gerçek `cm`/`mm` ölçümü veya boya mikron kalınlığı ölçümü yapılamaz.
* Bu nedenle `app/vision.py` tarafından hesaplanan `parca_hasar_orani_pct = (hasar_kesisim_pikseli / parca_maske_pikseli) × 100` metriği, **sistem içi bir 2D şiddet vekil metriğidir (proxy)** ve hiçbir zaman *"kanunda %5 yazıyor"* şeklinde sunulmamalıdır; bu bantlar **tek başına otomatik onarım veya parça değişimi kararı vermez**, fiziki eksper ön değerlendirmesi için sıralama sağlar.
* **Ölçek & Yuvarlama Notu:** Aynı `%5` oranı büyük bir panelde (`Tavan`, `Kaput`) fiziksel olarak çok daha geniş bir alana karşılık gelirken, küçük bir parçada (`Ayna`, `Ön Panjur`, `Far / Stop`) çok küçük bir bölgeyi ifade eder. Ayrıca `app/vision.py` ham yüzdeyi `< 5.0` (`Küçük`), `5.0 <= x <= 20.0` (`Orta`), `> 20.0` (`Büyük`) olarak sınıflandırıp ardından 2 ondalığa yuvarladığı için `4.999%` gibi sınır değerler ekranda `5.00` görünse dahi `Küçük` bandında raporlanabilir. `Bilinmeyen Parça` durumunda ise oran parça yüzeyine değil **tüm görsel alanına** (`gorsel_hasar_orani_pct`) göredir.

## 2D Maske Alan Oranı Şiddet Sınıflandırması (Sistem İçi Proxy: <5%, %5–%20 dahil, >%20)
`app/vision.py` (`classify_severity`) her tespit için aşağıdaki 3 şiddet bandını üretir:
* **`Küçük` (`< %5` parça yüzeyi):** Mini onarım (PDR / lokal boya / pasta-cila) veya hafif plastik onarımı için öncelikli aday. Kesin mini onarım uygunluğu servisin fiziksel `cm` ölçümü ve poliçe şartlarıyla teyit edilir.
* **`Orta` (`%5` ve `%20` dahil, `%5 <= alan <= %20`):** Standart kaporta düzeltme + boya (AZT Kademe III) veya plastik onarım + boya (AZT K2/K3) bandı. *(AZT K3 yüzeysel çizik/aşınma sınırındaki %15 tanımı plastik çatlak kaynağı için kesim eşiği değildir; yırtık/çatlakta malzeme kodu ve bağlantı bütünlüğü esas alınır.)*
* **`Büyük` (`> %20` parça yüzeyi):** Yüksek alanlı deformasyon; sac uzaması, yapısal risk veya onarım maliyetinin yeni parça bedelini aşması (ekonomik onarım takdiri) nedeniyle **parça değişimi veya kapsamlı onarım** için fiziki eksper kontrolü gerektirir.

## AZT Boya Kademeleri ve Spot Boya Bölge Kuralları (Özet Referans)
* **AZT Metal Panel Boya Kademeleri (`05_azt_paint_calculation_v2020.pdf`):**
  * **Kademe I:** Yeni parça boyası (`I-E` kaynaklı parça, `I-M` cıvatalı parça).
  * **Kademe II:** Macunsuz yüzey/renk geçişi boyası.
  * **Kademe III:** Parça yüzeyinin %50'sine kadar macun/dolgu gerektiren onarım boyası.
  * **Kademe IV:** Parça yüzeyinin %50'sinden fazlasında macun/dolgu gerektiren ağır onarım boyası.
* **AZT Plastik Parça Boya Kademeleri (`K1N`, `K1G`, `K1R`, `K2`, `K3`):**
  * **`K1N`:** Yeni plastikte yaş-üstü-yaş dolgu astarı + son kat.
  * **`K1G`:** Yeni plastikte kurutulup zımparalanan dolgu astarı + son kat (gözenekli PUR dahil).
  * **`K1R`:** Fabrika astarı boyaya hazır yeni plastik veya tek kat yapışma astarıyla boyanan düzgün ham plastik.
  * **`K2`:** Mevcut boyalı plastikte dolgu/macun gerektirmeyen yüzeysel çizik ve yeniden boyama.
  * **`K3`:** Mevcut plastikte lokal tesviye + dolgu + astar + son kat (standart tarif: derinlik ≤ 1 mm, küçük parçada ≤ 2 dm², büyük tamponda ≤ %15 yüzey; çatlak kaynağı veya kırık ayak tamiri ayrıca değerlendirilir).
* **AZT Spot Boya Genel Şartları & Bölge Kuralı (`05_azt_paint_calculation_v2020.pdf`, s. 22–23):**
  * Spot boya tüm bölgelerde (Zone C dahil) ancak genel şartlar sağlanıyorsa uygulanabilir: olağan şartlarda **≤ 3,5 cm** çap, parça başına tek hasar noktası, parlak 2 katlı sistem ve araç üzerinde işlem (tampon yan/köşe sıyrığı istisnası dahil).
  * **Zone A (Yatay yüzeyler: `Kaput`, `Tavan`, sedan `Bagaj` üst yatay yüzeyi):** Spot boya teknik ve görsel olarak **uygun değildir**; tam parça boyası gerekir.
  * **Zone B (Dikey yüzeyler: `Kapı`, `Çamurluk`, `Bagaj` dikey yüzeyi):** Yalnızca kenar/çıta yakınında ve uygun renkte sınırlı olarak önerilir.
  * **Zone C (Alt/gizli yüzeyler: `Marşpiyel`, alt tampon etekleri):** Yukarıdaki genel spot şartları sağlandığında teknik olarak uygundur.
