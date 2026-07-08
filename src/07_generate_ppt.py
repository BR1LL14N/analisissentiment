import os
from pptx import Presentation
from pptx.util import Inches, Pt

def add_slide(prs, title, layout_idx=1):
    slide_layout = prs.slide_layouts[layout_idx]
    slide = prs.slides.add_slide(slide_layout)
    if slide.shapes.title:
        slide.shapes.title.text = title
    return slide

def main():
    print("Menginisialisasi PPTX...")
    prs = Presentation()
    
    # Set to 16:9 Widescreen
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    
    # Slide 1: Cover
    print("Membuat Slide 1...")
    slide1 = add_slide(prs, "Analisis Sentimen Komentar YouTube", 0) # 0 = Title Slide
    subtitle = slide1.placeholders[1]
    subtitle.text = ("Perbandingan Lexicon-Based & Large Language Model\n"
                     "Studi Kasus: Video '3.3 EMANG BOLEH SE OP INI ??' (Andi Maraya)\n\n"
                     "Muhammad Brillian Alif\n"
                     "06.2023.1.07663\n"
                     "Sistem Temu Kembali Informasi")

    # Slide 2: Latar Belakang
    print("Membuat Slide 2...")
    slide2 = add_slide(prs, "Mengapa Analisis Sentimen Komentar YouTube Penting?", 1)
    tf2 = slide2.placeholders[1].text_frame
    tf2.text = "Data Opini Publik: Setiap hari jutaan komentar ditinggalkan di YouTube, menjadi sumber opini penonton yang kaya namun tak terstruktur."
    p = tf2.add_paragraph()
    p.text = "Tantangan Bahasa Gaul: Komentar YouTube wilayah Indonesia penuh dengan kata slang, istilah gaming, dan struktur informal."
    p = tf2.add_paragraph()
    p.text = "Masalah Utama: Mana pendekatan yang lebih akurat?"
    p1 = tf2.add_paragraph()
    p1.text = "Pendekatan klasik menggunakan kamus kata baku (Lexicon)"
    p1.level = 1
    p2 = tf2.add_paragraph()
    p2.text = "Pendekatan kecerdasan buatan berbasis konteks kalimat (AI / LLM)"
    p2.level = 1

    # Slide 3: Tujuan
    print("Membuat Slide 3...")
    slide3 = add_slide(prs, "Tujuan Evaluasi", 1)
    tf3 = slide3.placeholders[1].text_frame
    tf3.text = "Membuat Acuan (Ground Truth): Menganotasi secara manual 172 komentar YouTube ke dalam 3 kelas sentimen (Positif, Negatif, Netral)."
    tf3.add_paragraph().text = "Implementasi Lexicon: Mengklasifikasikan sentimen menggunakan metode hitung kata berdasarkan kamus akademis InSet Lexicon."
    tf3.add_paragraph().text = "Implementasi AI: Mengklasifikasikan sentimen secara zero-shot menggunakan Meta Llama 3.1 8B via layanan NVIDIA NIM."
    tf3.add_paragraph().text = "Perbandingan Performa: Membandingkan Akurasi, F1-Score, dan Cohen's Kappa dari kedua algoritma terhadap Ground Truth."

    # Slide 4: Metodologi
    print("Membuat Slide 4...")
    slide4 = add_slide(prs, "Pipeline Pemrosesan Data", 1)
    tf4 = slide4.placeholders[1].text_frame
    tf4.text = "1. Data Collection: Scraping 175 komentar via YouTube Data API v3."
    tf4.add_paragraph().text = "2. Preprocessing: Cleansing emoji, hashtag, dan Stemming (Sastrawi) menjadi 172 baris data bersih."
    tf4.add_paragraph().text = "3. Lexicon Classifier: Menghitung bobot sentimen teks berdasarkan kecocokan kata dari kamus InSet."
    tf4.add_paragraph().text = "4. LLM Classifier: Mengirim instruksi deteksi sentimen per batch ke Llama 3.1 API."
    tf4.add_paragraph().text = "5. Evaluasi: Perhitungan Confusion Matrix dan Akurasi metrik evaluasi final."

    # Slide 5: Dashboard UI
    print("Membuat Slide 5...")
    slide5 = add_slide(prs, "Implementasi Antarmuka (UI) Evaluasi Sentimen", 5) # 5 = Title Only
    
    dashboard_img = "dashboard.png"
    daftarkomen_img = "daftarKomen.png"
    
    if os.path.exists(dashboard_img):
        # Left side
        slide5.shapes.add_picture(dashboard_img, Inches(0.5), Inches(2), width=Inches(6.0))
    else:
        print(f"Warning: {dashboard_img} not found.")
        
    if os.path.exists(daftarkomen_img):
        # Right side
        slide5.shapes.add_picture(daftarkomen_img, Inches(6.8), Inches(2), width=Inches(6.0))
    else:
        print(f"Warning: {daftarkomen_img} not found.")
        
    txBox = slide5.shapes.add_textbox(Inches(0.5), Inches(6.5), Inches(12), Inches(1))
    tf5 = txBox.text_frame
    tf5.text = "Sistem mampu menampilkan hasil perbandingan tiga metode (AI, Lexicon, Manual) secara simultan melalui antarmuka web interaktif."

    # Slide 6: Hasil Perbandingan
    print("Membuat Slide 6...")
    slide6 = add_slide(prs, "Hasil Evaluasi Akurasi: AI vs Lexicon", 5) # Title Only
    chart_img = "chart.png"
    
    if os.path.exists(chart_img):
        slide6.shapes.add_picture(chart_img, Inches(0.5), Inches(1.8), height=Inches(5.0))
    else:
        print(f"Warning: {chart_img} not found.")
        
    txBox2 = slide6.shapes.add_textbox(Inches(6.5), Inches(2.0), Inches(6), Inches(4))
    tf6 = txBox2.text_frame
    tf6.word_wrap = True
    p = tf6.paragraphs[0]
    p.text = "Akurasi Keseluruhan:"
    p.font.bold = True
    tf6.add_paragraph().text = "- AI (Llama 3.1) = 45.93%"
    tf6.add_paragraph().text = "- Lexicon (InSet) = 30.81%"
    
    p = tf6.add_paragraph()
    p.text = "Selisih: AI unggul +15.12%"
    p.font.bold = True
    
    tf6.add_paragraph().text = ""
    p = tf6.add_paragraph()
    p.text = "Analisa Utama:"
    p.font.bold = True
    tf6.add_paragraph().text = "LLM mampu mengenali bahasa slang/unggahan (glazing, OP) secara kontekstual, sementara Lexicon mengalami kebuntuan pada kosa kata baku."

    # Slide 7: Analisis Confusion Matrix
    print("Membuat Slide 7...")
    slide7 = add_slide(prs, "Titik Buta (Blind Spots) Kedua Model", 5)
    cm_img = os.path.join("data", "processed", "confusion_matrix.png")
    
    if os.path.exists(cm_img):
        slide7.shapes.add_picture(cm_img, Inches(0.5), Inches(2.0), width=Inches(7.0))
    else:
        print(f"Warning: {cm_img} not found.")
        
    txBox3 = slide7.shapes.add_textbox(Inches(8.0), Inches(2.0), Inches(5), Inches(5))
    tf7 = txBox3.text_frame
    tf7.word_wrap = True
    
    p = tf7.paragraphs[0]
    p.text = "Kesalahan Lexicon (Matriks Kanan):"
    p.font.bold = True
    tf7.add_paragraph().text = "Terlalu pesimis. Banyak komentar netral dan positif dihukum menjadi negatif hanya karena 1 kata asing."
    
    tf7.add_paragraph().text = ""
    
    p = tf7.add_paragraph()
    p.text = "Kesalahan AI (Matriks Kiri):"
    p.font.bold = True
    tf7.add_paragraph().text = "Bias positif. Llama sering menebak kalimat netral (observasional) sebagai ungkapan proaktif/pujian."

    # Slide 8: Kesimpulan
    print("Membuat Slide 8...")
    slide8 = add_slide(prs, "Kesimpulan & Saran", 1)
    tf8 = slide8.placeholders[1].text_frame
    tf8.text = "Kesimpulan 1: Untuk teks komentar dinamis dan informal, pendekatan berbasis konteks (AI/LLM) terbukti jauh lebih unggul dan fleksibel dibanding teknik leksikon."
    tf8.add_paragraph().text = "Kesimpulan 2: Akurasi AI sebesar 45,93% membuktikan bahwa klasifikasi bahasa slang Indonesia sangat kompleks karena banyak ambiguitas ejaan pengguna."
    
    tf8.add_paragraph().text = "Saran Ke Depan:"
    p = tf8.add_paragraph()
    p.text = "Pengembangan kamus kata gaul (Slang Lexicon) khusus komunitas gaming."
    p.level = 1
    p = tf8.add_paragraph()
    p.text = "Penerapan metode Few-Shot Prompting pada AI untuk mengajarkan bahasa slang lokal."
    p.level = 1
    
    output_path = "Laporan_STKI_Sentimen.pptx"
    print(f"Menyimpan presentasi ke {output_path}...")
    prs.save(output_path)
    print("Selesai!")

if __name__ == "__main__":
    main()
