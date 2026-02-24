#  Aksa-Course-Assistant (Local RAG)

Bu proje, yerel dökümanlarınız (PDF) üzerinden soru-cevap yapabilmenizi sağlayan, tamamen yerel (local) çalışan bir **RAG (Retrieval-Augmented Generation)** uygulamasıdır. **Ollama**, **LangChain** ve **Streamlit** kullanılarak geliştirilmiştir.

##  Öne Çıkan Özellikler
* **Tamamen Yerel:** Verileriniz bilgisayarınızdan dışarı çıkmaz. LLM ve Vector DB yerelinizde çalışır.
* **GPU Hızlandırma:** PyTorch üzerinden CUDA desteği ile hızlı embedding üretimi ve düşük gecikme.
* **Akıllı Arama:** `ChromaDB` ve `HuggingFaceEmbeddings` ile semantik arama (anlamsal ilişkilendirme) yeteneği.
* **Şeffaf Yanıtlar:** Üretilen cevapların hangi PDF'den ve hangi sayfadan alındığını gösteren referans sistemi.

##  Tech Stack
* **Arayüz:** Streamlit
* **Orkestrasyon:** LangChain
* **LLM:** Ollama (Llama 3.1)
* **Vektör Veritabanı:** ChromaDB
* **Embedding Modeli:** `sentence-transformers/all-MiniLM-L6-v2`
* **Dil:** Python

## Gereksinimler
Sistemi çalıştırmadan önce aşağıdaki bileşenlerin yüklü olduğundan emin olun:
1.  **Ollama:** [ollama.com](https://ollama.com/) adresinden indirin ve `ollama run llama3.1` komutuyla modeli sisteminize dahil edin.
2.  **Python 3.10+**
3.  **CUDA (Opsiyonel):** NVIDIA GPU kullanıyorsanız CUDA toolkit yüklü olması hızı ciddi oranda artıracaktır.

##  Kurulum

1.  **Repoyu klonlayın:**
    ```bash
    git clone [https://github.com/karakuzuibrahim/Aksa-Course-Assistant.git](https://github.com/karakuzuibrahim/Aksa-Course-Assistant.git)
    cd Aksa-Course-Assistant
    ```

2.  **Gerekli kütüphaneleri yükleyin:**
    ```bash
    pip install streamlit langchain langchain-community chromadb pypdf sentence-transformers torch
    ```

3.  **Dökümanları Hazırlayın:**
    * Proje dizininde `data` isimli bir klasör oluşturun ve içine analiz etmek istediğiniz PDF ders notlarını veya dökümanları yükleyin.

##  Çalıştırma

Uygulamayı başlatmak için terminale şu komutu yazın:
```bash
streamlit run app.py
