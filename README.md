# Project-anime — Local-first cinematic manhwa studio

**Durum:** Araştırma ve teknik tasarım (22 Aralık 2026). Uygulama ve gerçek performans testleri henüz yapılmadı.

## Vizyon

Kullanıcıdan gelen, kullanımına yetkili olduğu renkli manhwa PDF'sini sinematik, seslendirilmiş, izlenebilir bir videoya dönüştürmek. Orijinal çizgi ve hikâye korunacak; her panel tam animasyon olmak zorunda değil. Diyalog, karakter duyguları, ağız hareketleri, ortam sesleri ve müzik yüksek kalite hedefinin parçasıdır.

- İlk pilot: PDF'nin ilk anlatı bütünlüğünü oluşturan yaklaşık 10 saniye; kullanıcı sahneyi ve aşamaları inceleyebilecek.
- İlk tam bölüm hedefi: yaklaşık 10 dakika; çalışma süresi 6–8 saat (donanım benchmark ile doğrulanacak).
- Maksimum API bütçesi: $2/bölüm. LLM dışında varsayılan olarak her işlem yerel. Elektrik maliyeti ayrıca ölçülecek.
- Hedef donanım: i7-14700HX, RTX 4060 Laptop 8 GB VRAM, mevcut 16 GB RAM. 32 GB RAM yükseltmesi performans adayıdır; ölçülmeden şart sayılmaz.
- Çıktı: 16:9, 1920×1080 hedef teslim, 24 fps, MP4; yerel üretim daha düşük çözünürlükte olabilir. Upscale gerçek kaynak detayının yerini tutmaz.
- Veri ve içerik yerel kalır; ücretli veya uzaktan görsel işlem kabul edilen içeriğe, sağlayıcı şartlarına ve açık kullanıcı seçimine bağlıdır. Kaynak PDF, model ağırlıkları, veri setleri ve kişisel/render çıktıları bu repo'ya yüklenmez.
- Bu depo özel araştırma ve dokümantasyon içindir. Henüz uygulanmış bir özellik veya doğrulanmış kalite iddiası yoktur.

## Dokümantasyon

1. [Ürün gereksinimleri ve arayüz](PRODUCT_DESIGN.md)
2. [PDF, panel ve manhwa feature çıkarımı](FEATURE_EXTRACTION.md)
3. [Üretim mimarisi, orkestrasyon ve veri sözleşmeleri](ARCHITECTURE.md)
4. [Modeller, araçlar, yedekler ve kaynaklar](TOOL_RESEARCH.md)
5. [Ses, müzik, efekt ve lip-sync](AUDIO_DESIGN.md)
6. [Pilot, ölçümler, bütçe ve geliştirme aşamaları](PILOT_AND_ROADMAP.md)

Önerilen başlangıç: MiniMax H3 FL2VA + seçici animasyon/2.5D, Chatterbox ses, MAGI panel/karakter tespiti ve Qwen3-VL/DeepSeek sahne analizi. Modeller pilotun karşılaştırma sonuçlarına göre değiştirilebilir.
