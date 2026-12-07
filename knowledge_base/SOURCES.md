# Knowledge Base Kaynak Envanteri (`SOURCES.md`)

Bu doküman, RAG bilgi tabanını oluşturan **4 küratörlü Markdown rehberini** ve bunların dayandığı **`knowledge_base/official_pdfs/`** altındaki resmî/teknik kaynak PDF'leri listeler.

---

## 1. Küratörlü RAG Markdown Rehberleri (`knowledge_base/*.md`)

| Dosya | RAG İçindeki Rolü |
| :--- | :--- |
| `01_mevzuat_ve_kasko_kurallari.md` | TSB Kasko (`B.3 §3.1`, `B.3.3.2.1`, `B.3.3.2.2`, `A.4.15` lastik teminatı), Trafik Genel Şartları (`B.2 §2.1`, 2026 güncelleme notu), SEDDK `2025/12` ağır hasar (%60) eşiği ve Anadolu/Ray/Aksigorta Mini Onarım fiziksel `cm` sınırları. |
| `02_olcum_metodolojisi_ve_siddet_esikleri.md` | Resmî fiziksel ölçüm kuralları (`cm` / `mm` / `µm`) ile `app/vision.py`'nin 2D piksel alan oranı proxy'si (`<5%` Küçük, `%5–%20` dahil Orta, `>%20` Büyük) arasındaki metodolojik ayrım + AZT Metal (I–IV), Plastik (`K1N/K1G/K1R/K2/K3`) ve Spot Boya Zone A/B/C kuralları. |
| `03_parca_bazli_hasar_karar_matrisi.md` | `app/vision.py` içindeki tüm **13 parça grubu + `Bilinmeyen Parça`** (`Tampon`, `Kapı`, `Çamurluk` [ön cıvatalı vs. arka kaynaklı], `Kaput`, `Bagaj`, `Tavan`, `Marşpiyel` [sac vs. sökülebilir kaplama], `Ön Panjur`, `Far / Stop`, `Cam`, `Ayna`, `Tekerlek` [lastik + jant], `Plaka`) × **6 hasar sınıfı** karar kuralları, ADAS kısıtları ve gizli hasar listesi. |
| `04_iscilik_ve_sure_tahmin_rehberi.md` | DeKoLaKa (`10 AW = 1 saat`) formülü, AZT hazırlık saatleri, Audatex/DAT birim dönüşüm notu, parça bazlı fiili işçilik saati ve teslim günü tabloları, çoklu parça örtüşme kuralları ve gecikme risk faktörleri. |

---

## 2. İndirilen Resmî ve Teknik Kaynak PDF'leri (`knowledge_base/official_pdfs/`)

| Dosya Adı | Boyut | Yayımlayan Kurum | Kaynak URL |
| :--- | :---: | :--- | :--- |
| `01_tsb_kasko_genel_sartlari.pdf` | 172 KB | Türkiye Sigorta Birliği (TSB) | https://www.tsb.org.tr/content/Legislations/Kara_Araclar%C4%B1_Kasko_Sigortas%C4%B1_Genel_Sartlar%C4%B1.pdf |
| `02_tsb_trafik_genel_sartlari.pdf` | 1.192 KB | Türkiye Sigorta Birliği (TSB) | https://www.tsb.org.tr/content/Legislations/Trafik_Genel_%C5%9Eartlar%C4%B1_06122021__Ekler_Dahil.pdf |
| `03_anadolu_mini_onarim.pdf` | 210 KB | Anadolu Sigorta (Auto King) | https://www.anadolusigorta.com.tr/i/assets/images/documan/Anadolu_mini_onarim.pdf |
| `04_ray_sigorta_ucretsiz_hizmetler.pdf` | 1.030 KB | Ray Sigorta (RS Servis) | https://www.raysigorta.com.tr/Cms_Data/Contents/RaySigortaDB/Media/doc/Kasko_Police_Kapsamindaki_Ucretsiz_Hizmetler_Baslangic_vF_112021.pdf |
| `05_azt_paint_calculation_v2020.pdf` | 15.317 KB | AZT Automotive GmbH | https://audatex.ro/ax/informatii-utile/docs/proceduri-de-lucru/AZT%20Paint%20Calculation_System%20Description%20v.2020_EN.pdf |
| `06_dekolaka_ausbeularbeiten_2020.pdf` | 50 KB | AZT / DAT / Generali | https://www.azt-automotive.com/_Resources/Persistent/67944739809c2fb3892246bcde1ae08e9a446ed9/DeKoLaKa_Kalkulationshilfe%20Ausbeularbeiten_2020-03-03.pdf |
| `07_aksigorta_mini_onarim.pdf` | 1.958 KB | Aksigorta (RS Servis / Auto King) | https://www.aksigorta.com.tr/uploads/286/7e30b577-ecc4-46c8-a77e-36434aee6231.pdf |
| `08_neova_rs_mini_onarim_2025.pdf` | 8.288 KB | Neova Sigorta (RS Servis) | https://web-cdn.neova.com.tr/files/pdf/other/rs-mini-onarim-brosur-11-19-2025-15-15-17.pdf |
| `09_azt_plastic_delivery_states.pdf` | 358 KB | AZT Automotive GmbH | https://www.azt-automotive.com/_Resources/Persistent/a36672ce2d3f3a5c5050c16d58140f02020ea2af/AZT-Information_Anlieferungszustand%20von%20Kunststoffbauteilen.pdf |
| `10_thatcham_lighting_repair_insight.pdf` | 1.396 KB | Thatcham Research | https://www.thatcham.org/wp-content/uploads/2023/05/Lighting-Repair-Insight-for-Members.pdf |
| `11_euwa_wheel_repair_standard.pdf` | 400 KB | EUWA (European Wheel Manufacturers) | https://www.euwa.org/wp-content/uploads/2011/05/EUWA-ES-Standard-1.07-June-2020-Issue-English.pdf |
| `12_myk_govde_boya_seviye5.pdf` | 620 KB | Mesleki Yeterlilik Kurumu (MYK) | https://portal.myk.gov.tr/index.php?dl=2013/4/8/0.663398001365423316_otomotiv_govde_ve_boya_onarimcisi_seviye_5.pdf |
| `14_sigorta_eksperleri_yonetmeligi.pdf` | 75 KB | TSB Mevzuat Arşivi | https://www.tsb.org.tr/content/Legislations/Sigorta_Eksperleri_Yonetmeligi.pdf |

### İndirilemeyen Kaynak Notu
* `13_esdeger_parca_genelgesi_2015_2.pdf` (`tobb.org.tr`): Yerel SSL sertifika doğrulama hatası (`CERTIFICATE_VERIFY_FAILED`) nedeniyle indirilemedi; ancak eşdeğer parça kullanım/etiket esasları `01_mevzuat_ve_kasko_kurallari.md` içinde özetlenmiştir.
