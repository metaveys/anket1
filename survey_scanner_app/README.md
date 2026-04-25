# Fotoğraftan Anket Okuma ve Excel Veri Hazırlama

Tek sayfalık 5’li Likert optik formlarının fotoğrafından puan okuma, manuel kontrol ve Excel/CSV dışa aktarımı için masaüstü uygulaması.

## Kurulum

Python 3.10 veya üzeri önerilir.

```bash
cd survey_scanner_app
pip install -r requirements.txt
python main.py
```

## Kullanım (özet)

1. **Yeni Proje**: `Dosya > Yeni Proje` veya araç çubuğundan proje adı verin. Proje klasörü `projects/` altında oluşur.
2. **Boş form**: `Şablon > Boş Form Yükle` ile taranmış boş anketi (PNG/JPEG vb.) projeye kopyalayın.
3. **Şablon**: `Cevap Alanlarını Tanımla` / `Şablon > Şablon Düzenle` ile her soru için sırayla **5 kutu** çizin. Önce **Yeni soru başlat** deyin, sonra soldan sağa kutuları sürükleyerek işaretleyin. İsterseniz soru seçip **Ters kodlama** ve **Alt boyut** bilgisini uygulayın. **Şablonu kaydet** ile `template.json` oluşur.
4. **Fotoğraflar**: `Fotoğraf Yükle` ile doldurulmuş formları ekleyin (dosyalar `photos/` altına kopyalanır).
5. **Okuma**: `Anketleri Oku` ile OMR çalışır. Eşik değerini `Ayarlar > Okuma Ayarları` menüsünden değiştirebilirsiniz (varsayılan 0,18).
6. **Kontrol**: `Sonuçları Kontrol Et` ile tablo ve sağda görsel görünür. Soru hücresine tıklayınca yakınlaştırılmış bölge gösterilir. Şüpheli hücreler sarı, çoklu işaret kırmızıdır. Çift tıklayarak değeri düzeltin.
7. **Dışa aktarma**: `Excel’e Aktar` üç sayfa üretir: **Veri Seti**, **Kod Kitabı**, **Okuma Raporu**. `CSV’ye Aktar` tek dosya veri setidir.
8. **Özet**: `Raporlar > Özet İstatistik` ile frekans, ortalama, standart sapma ve boş sayıları görün.

## Örnek demo proje

`Yardım > Örnek demo proje oluştur` ile küçük bir boş form, üç soruluk şablon ve proje dosyası üretilir. Ardından `Dosya > Proje Aç` ile oluşturulan klasörü seçebilirsiniz.

## Teknik notlar

- Görüntü işleme: gri tonlama, gürültü azaltma, CLAHE, basit deskew, şablon piksel boyutuna yeniden ölçekleme ve kutu bazında doluluk oranı.
- İlk sürüm çok sayfalı formları, otomatik kutu algılamayı ve SPSS `.sav` çıktısını kapsamaz; `pyreadstat` ileride eklenebilir.

## Lisans

Örnek eğitim amaçlı proje; kullanım sorumluluğu size aittir.
