from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QTextBrowser, QVBoxLayout, QWidget


_GUIDE_HTML = """
<html><head><meta charset="utf-8"/><style>
body { font-family: Segoe UI, sans-serif; font-size: 13px; line-height: 1.45; }
h1 { font-size: 18px; }
h2 { font-size: 15px; margin-top: 1.2em; }
ul { margin: 0.4em 0 0.6em 1.2em; }
.tip { background: #f5f5f5; padding: 8px; border-left: 4px solid #0078d4; margin: 8px 0; }
code { background: #eee; padding: 1px 4px; }
</style></head><body>

<h1>Kullanım kılavuzu</h1>
<p>Bu program, <b>tek sayfalık 5’li Likert</b> formlarının fotoğrafından işaretleri okur; sonuçları kontrol etmenizi ve Excel/CSV olarak dışa aktarmanızı sağlar.</p>

<h2>1. Çalıştırma</h2>
<p><code>survey_scanner_app</code> klasöründe terminal açıp:</p>
<pre>python main.py</pre>

<h2>2. İlk kurulum — proje</h2>
<ul>
<li><b>Dosya &gt; Yeni Proje</b> (veya araç çubuğu) ile proje adı verin. Klasör <code>projects/</code> altında oluşur.</li>
<li>Mevcut çalışmaya dönmek için <b>Dosya &gt; Proje Aç</b> ile proje klasörünü seçin (içinde <code>project.json</code> olmalı).</li>
<li>Arada <b>Dosya &gt; Projeyi Kaydet</b> ile kaydedin.</li>
</ul>

<h2>3. Boş form ve şablon</h2>
<ul>
<li><b>Şablon &gt; Boş Form Yükle</b>: Taradığınız <b>boş</b> anket görselini seçin; dosya proje klasörüne kopyalanır.</li>
<li><b>Cevap Alanlarını Tanımla</b> / <b>Şablon &gt; Şablon Düzenle</b>: Her soru için <b>önce “Yeni soru başlat”</b> deyin; ardından soldan sağa <b>5 kutuyu</b> fareyle sürükleyerek çizin (1–5. seçenek sırasıyla kaydedilir).</li>
<li>İsterseniz soldaki listeden soru seçip <b>Ters kodlama</b> ve <b>Alt boyut</b> girin; <b>Meta bilgiyi uygula</b> deyin.</li>
<li><b>Şablonu kaydet</b> ile <code>template.json</code> oluşur. Okuma, bu koordinatlara göre yapılır; boş form ile doldurulmuş formların aynı hizada ve benzer çözünürlükte olması okumayı kolaylaştırır.</li>
</ul>
<div class="tip"><b>İpucu:</b> Hızlı deneme için <b>Yardım &gt; Örnek demo proje oluştur</b> kullanın; sonra <b>Dosya &gt; Proje Aç</b> ile oluşan demo klasörünü açın.</div>

<h2>4. Anket fotoğrafları ve otomatik okuma</h2>
<ul>
<li><b>Fotoğraf Yükle</b> / <b>İşlem &gt; Anket Fotoğrafları Yükle</b>: İşaretli formları seçin; kopyalar <code>photos/</code> altına alınır.</li>
<li><b>Anketleri Oku</b>: Şablona göre her soru için doluluk hesaplanır. Eşik varsayılan <b>0,18</b>; <b>Ayarlar &gt; Okuma Ayarları</b> ile değiştirebilirsiniz.</li>
<li>Boş, tek işaret, çoklu işaret veya birbirine çok yakın doluluklar uygun şekilde işaretlenir; şüpheli hücreler manuel kontrole bırakılır.</li>
</ul>

<h2>5. Manuel kontrol ve renkler</h2>
<ul>
<li><b>Sonuçları Kontrol Et</b> / <b>Raporlar &gt; Veri Seti</b>: Tablo ve sağda ilgili görsel.</li>
<li>Soru hücresine tıklayınca sağda o sorunun kutuları <b>yakınlaştırılmış</b> gösterilir.</li>
<li><b>Sarı</b>: şüpheli; <b>kırmızı</b>: çoklu işaret; <b>gri</b>: boş. Hücreye <b>çift tıklayarak</b> 1–5 veya boş seçebilirsiniz.</li>
</ul>

<h2>6. Dışa aktarma</h2>
<ul>
<li><b>Excel’e Aktar</b>: Sayfa 1 veri seti, 2 kod kitabı, 3 okuma özeti.</li>
<li><b>CSV’ye Aktar</b>: Tek tablo veri seti.</li>
<li>Excel açıkken aynı dosyaya yazılırsa hata alırsınız; dosyayı kapatıp tekrar deneyin.</li>
</ul>

<h2>7. Özet istatistik</h2>
<p><b>Raporlar &gt; Özet İstatistik</b>: Her değişken için N, ortalama, standart sapma, boş sayısı ve 1–5 frekansları.</p>

<h2>8. Sık sorunlar</h2>
<ul>
<li><b>Şablon yokken okuma</b>: Önce şablonu kaydedin.</li>
<li><b>Desteklenmeyen dosya</b>: PNG, JPEG, BMP, TIFF, WebP kullanın.</li>
<li><b>Okuma kötü</b>: Işık/gölge ve eğiklik; eşiği ayarlayın; kutuları şablonda biraz büyük çizin.</li>
</ul>

</body></html>
"""


class UserGuideDialog(QDialog):
    """Uygulama içi Türkçe kullanım kılavuzu."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kullanım kılavuzu")
        self.resize(640, 560)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(_GUIDE_HTML)

        btn = QPushButton("Kapat")
        btn.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(btn)

        lay = QVBoxLayout(self)
        lay.addWidget(browser)
        lay.addLayout(row)
